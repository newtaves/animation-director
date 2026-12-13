"""Stage node factories. Each node produces artifacts, records hashes, and clears flags."""
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings
from ..engine.catalog import SceneSpec, merge_palette, normalize_spec
from ..engine.qa import check_stills
from ..engine.renderer import Renderer
from ..engine.synth import build_mix
from ..engine.timing import build_voice_track
from ..llm import LLMClient
from ..prompts import (AUDIO_SYSTEM, FACTS_SYSTEM, QA_SYSTEM, SCRIPT_SYSTEM,
                       STORYBOARD_SYSTEM, audio_user, facts_user,
                       qa_user, script_revise_user, script_user,
                       storyboard_user)
from ..state import JobState
from ..store import JobStore
from ..utils import STAGE_ORDER
from .schemas import AudioSpec, FactsSpec, QaReport, ScriptSpec

PRIMARY_ARTIFACT = {"research": "facts", "script": "script", "voice": "words",
                    "storyboard": "scene_spec", "audio": "audio_spec",
                    "render": "stills", "qa": "qa_report", "mux": "final"}


def _skipped(state: JobState, stage: str) -> bool:
    """True during a redo for stages before the redo target: keep old artifacts."""
    rf = state.get("redo_from")
    if not rf:
        return False
    try:
        return STAGE_ORDER.index(stage) < STAGE_ORDER.index(rf)
    except ValueError:
        return False


def _skip_pass(state: JobState, stage: str) -> dict:
    return {"stage_statuses": {stage: "approved"}}


@dataclass
class Deps:
    settings: Settings
    store: JobStore
    llm: LLMClient
    use_fake_tts: bool = False


def _artifact_entry(state: JobState, store: JobStore, name: str, path: Path) -> dict:
    return {name: store.record_artifact(state, name, path)}


def _save_prev(state: JobState, name: str, path: Path) -> None:
    """Keep the previous revision beside the artifact for diffing."""
    entry = (state.get("artifacts") or {}).get(name)
    if entry and Path(entry["path"]).exists():
        prev = path.parent / f"_prev_{name}_{entry.get('revision', 1)}.json"
        try:
            shutil.copyfile(entry["path"], prev)
        except OSError:
            pass


# ---------------- web search ----------------
def web_search(topic: str, n: int = 6) -> list[dict]:
    try:
        from ddgs import DDGS
        with DDGS() as d:
            rows = d.text(topic, max_results=n) or []
        return [{"title": r.get("title", ""), "body": r.get("body", ""), "url": r.get("href", "")}
                for r in rows]
    except Exception:  # noqa: BLE001 — offline is fine, facts get flagged unverified
        return []


# ---------------- stage nodes ----------------
def make_research(d: Deps):
    def research(state: JobState) -> dict:
        if _skipped(state, "research"):
            return _skip_pass(state, "research")
        topic = state["topic"]
        path = d.store.artifact_path(state["job_id"], "facts.json")
        if state.get("manual_edit"):
            facts = FactsSpec.model_validate(json.loads(path.read_text(encoding="utf-8")))
        else:
            snippets = web_search(topic)
            facts = d.llm.complete_json(FACTS_SYSTEM, facts_user(topic, snippets), FactsSpec)
            _save_prev(state, "facts", path)
        path.write_text(json.dumps(facts.model_dump(), indent=1, ensure_ascii=False), encoding="utf-8")
        return {"facts": facts.model_dump(),
                "artifacts": _artifact_entry(state, d.store, "facts", path),
                "stage_statuses": {"research": "needs_review"},
                "manual_edit": False, "feedback": None, "review": None}
    return research


def make_script(d: Deps):
    def script(state: JobState) -> dict:
        if _skipped(state, "script"):
            return _skip_pass(state, "script")
        topic = state["topic"]
        path = d.store.artifact_path(state["job_id"], "script.json")
        feedback = state.get("feedback")
        previous = state.get("script")
        if state.get("manual_edit"):
            spec = ScriptSpec.model_validate(json.loads(path.read_text(encoding="utf-8")))
        else:
            last_err = ""
            for _ in range(3):
                if feedback and previous:
                    user = script_revise_user(topic, previous, feedback, state.get("facts"))
                else:
                    user = script_user(topic, state.get("facts"))
                if last_err:
                    user += f"\n\nPrevious attempt was rejected: {last_err}\nFix the word count and reply again."
                spec = d.llm.complete_json(SCRIPT_SYSTEM, user, ScriptSpec)
                if 105 <= spec.word_count <= 125:
                    break
                last_err = f"word count {spec.word_count} outside 110-120"
            _save_prev(state, "script", path)
        data = spec.model_dump()
        data["text"] = " ".join(s["text"] for s in data["sentences"])
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        revs = dict(state.get("revisions") or {})
        if feedback:
            revs["script"] = revs.get("script", 0) + 1
        return {"script": data, "artifacts": _artifact_entry(state, d.store, "script", path),
                "stage_statuses": {"script": "needs_review"},
                "revisions": revs, "manual_edit": False, "feedback": None, "review": None}
    return script


def make_voice(d: Deps):
    def voice(state: JobState) -> dict:
        if _skipped(state, "voice"):
            return _skip_pass(state, "voice")
        job = state["job_id"]
        audio_dir = d.store.artifacts_dir(job) / "audio"
        if state.get("manual_edit"):
            # human edited words/sentences/vo on disk: reload without re-synthesizing
            words = json.loads((audio_dir / "words_new.json").read_text(encoding="utf-8"))
            sentences = json.loads((audio_dir / "sentences.json").read_text(encoding="utf-8"))
            import wave
            with wave.open(str(audio_dir / "vo.wav"), "rb") as w:
                duration = w.getnframes() / w.getframerate()
            timings = {"duration": round(duration, 3), "words": words, "sentences": sentences}
        else:
            text = (state.get("script") or {}).get("text")
            if not text:
                raise RuntimeError("voice stage requires script.text")
            timings = build_voice_track(text, audio_dir, d.settings, use_fake=d.use_fake_tts)
        total = round(timings["duration"] + d.settings.tail, 3)
        arts = {}
        arts.update(_artifact_entry(state, d.store, "vo", audio_dir / "vo.wav"))
        arts.update(_artifact_entry(state, d.store, "words", audio_dir / "words_new.json"))
        arts.update(_artifact_entry(state, d.store, "sentences", audio_dir / "sentences.json"))
        return {"timings": timings, "duration": total, "artifacts": arts,
                "stage_statuses": {"voice": "needs_review"},
                "manual_edit": False, "feedback": None, "review": None}
    return voice


def make_storyboard(d: Deps):
    def storyboard(state: JobState) -> dict:
        if _skipped(state, "storyboard"):
            return _skip_pass(state, "storyboard")
        job = state["job_id"]
        timings = state.get("timings") or {}
        sentences = timings.get("sentences", [])
        total = float(state.get("duration") or timings.get("duration", 10.0))
        feedback = state.get("feedback")
        if state.get("manual_edit"):
            path = d.store.artifact_path(job, "scene_spec.json")
            raw = json.loads(path.read_text(encoding="utf-8"))
            spec = SceneSpec.model_validate(raw)
        else:
            user = storyboard_user(state["topic"], sentences, total)
            if feedback:
                user += (f"\n\nThe human reviewer rejected the previous storyboard and says:\n"
                         f"\"\"\"{feedback}\"\"\"\nApply the feedback and reply again.")
            if state.get("scene_spec"):
                user += ("\n\nPrevious storyboard JSON (revise it):\n"
                         + json.dumps(state["scene_spec"], ensure_ascii=False))
            spec = d.llm.complete_json(STORYBOARD_SYSTEM, user, SceneSpec)
        norm = normalize_spec(spec)
        merge_palette(norm)
        path = d.store.artifact_path(job, "scene_spec.json")
        _save_prev(state, "scene_spec", path)
        path.write_text(json.dumps(norm, indent=1, ensure_ascii=False), encoding="utf-8")
        revs = dict(state.get("revisions") or {})
        if feedback:
            revs["storyboard"] = revs.get("storyboard", 0) + 1
        return {"scene_spec": norm, "artifacts": _artifact_entry(state, d.store, "scene_spec", path),
                "stage_statuses": {"storyboard": "needs_review"}, "revisions": revs,
                "manual_edit": False, "feedback": None, "review": None}
    return storyboard


def make_audio(d: Deps):
    def audio(state: JobState) -> dict:
        if _skipped(state, "audio"):
            return _skip_pass(state, "audio")
        job = state["job_id"]
        timings = state.get("timings") or {}
        sentences = timings.get("sentences", [])
        spec_dict = state.get("scene_spec") or {}
        total = float(state.get("duration") or timings.get("duration", 10.0))
        cuts = [round(s["start"], 3) for s in spec_dict.get("scenes", [])][1:] or \
               [round(s["t0"], 3) for s in sentences][1:]
        whips = [round(w, 3) for w in spec_dict.get("whips", [])]
        if state.get("manual_edit"):
            path = d.store.artifact_path(job, "audio_spec.json")
            spec = AudioSpec.model_validate(json.loads(path.read_text(encoding="utf-8")))
        else:
            user = audio_user(sentences, cuts, whips, total)
            if state.get("feedback"):
                user += ("\n\nThe human reviewer says:\n"
                         + f"\"\"\"{state['feedback']}\"\"\"\nApply it and reply again.")
            spec = d.llm.complete_json(AUDIO_SYSTEM, user, AudioSpec)
        dump = spec.model_dump()
        dump["chords"].sort(key=lambda c: c["start"])
        dump["chords"][0]["start"] = 0.0
        dump["chords"][-1]["end"] = total
        for c in dump["cues"]:
            c["t"] = round(min(max(0.0, c["t"]), max(0.0, total - 0.05)), 3)
        path = d.store.artifact_path(job, "audio_spec.json")
        _save_prev(state, "audio_spec", path)
        path.write_text(json.dumps(dump, indent=1, ensure_ascii=False), encoding="utf-8")
        mix_path = d.store.artifact_path(job, "mix.wav")
        stats = build_mix(dump, d.store.artifacts_dir(job) / "audio" / "vo.wav", mix_path, total, d.settings)
        revs = dict(state.get("revisions") or {})
        if state.get("feedback"):
            revs["audio"] = revs.get("audio", 0) + 1
        arts = _artifact_entry(state, d.store, "audio_spec", path)
        arts.update(_artifact_entry(state, d.store, "mix", mix_path))
        return {"artifacts": arts, "stage_statuses": {"audio": "needs_review"},
                "revisions": revs, "manual_edit": False, "feedback": None, "review": None}
    return audio


def make_render(d: Deps):
    def render(state: JobState) -> dict:
        if _skipped(state, "render"):
            return _skip_pass(state, "render")
        job = state["job_id"]
        spec = state.get("scene_spec")
        timings = state.get("timings") or {}
        if not spec:
            raise RuntimeError("render stage requires scene_spec")
        w, h, fps = d.settings.dims(state.get("tiny", False))
        r = Renderer(spec, timings.get("words", []), w, h, fps)
        stills_dir = d.store.artifacts_dir(job) / "stills"
        stills_dir.mkdir(parents=True, exist_ok=True)
        for old in stills_dir.glob("qa_*.png"):
            old.unlink()
        scenes = spec["scenes"]
        take = max(1, min(d.settings.qa_still_count, len(scenes)))
        step = len(scenes) / take
        times = []
        for k in range(take):
            sc = scenes[int(k * step)]
            mid = (sc["start"] + sc["end"]) / 2
            times.append(round(min(mid, spec["total"] - 0.05), 2))
        still_paths = [r.render_still(t, stills_dir / f"qa_{t:08.2f}.png") for t in times]
        manifest = {"times": times,
                    "files": [p.name for p in still_paths],
                    "sha256": [d.store.record_artifact(state, f"still_{i}", p)["sha256"]
                               for i, p in enumerate(still_paths)]}
        manifest_path = stills_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        silent = r.render_video(d.store.artifact_path(job, "silent.mp4"), d.settings.ffmpeg)
        arts = _artifact_entry(state, d.store, "stills", manifest_path)
        arts.update(_artifact_entry(state, d.store, "silent", silent))
        return {"artifacts": arts, "stage_statuses": {"render": "needs_review"},
                "manual_edit": False, "feedback": None, "review": None}
    return render


def make_qa(d: Deps):
    def qa(state: JobState) -> dict:
        if _skipped(state, "qa"):
            return _skip_pass(state, "qa")
        job = state["job_id"]
        manifest = json.loads((d.store.artifacts_dir(job) / "stills" / "manifest.json").read_text())
        still_paths = [d.store.artifacts_dir(job) / "stills" / f for f in manifest["files"]]
        w, h, _ = d.settings.dims(state.get("tiny", False))
        det = check_stills(still_paths, w, h)
        report = {"verdict": "pass" if det["ok"] else "fix",
                  "summary": "deterministic checks only", "issues": det["issues"],
                  "deterministic": det}
        vision_failed = None
        if d.settings.qa_vision and not state.get("tiny", False):
            try:
                triage = d.llm.complete_json(
                    QA_SYSTEM, qa_user(det, manifest["files"], (state.get("script") or {}).get("title", "")),
                    QaReport, images=still_paths)
                issues = det["issues"] + [i.model_dump() for i in triage.issues]
                verdict = "pass" if (det["ok"] and triage.verdict == "pass") else "fix"
                report = {"verdict": verdict, "summary": triage.summary, "issues": issues,
                          "deterministic": det}
            except Exception as exc:  # noqa: BLE001 — vision QA is best-effort
                vision_failed = str(exc)[:120]
        if vision_failed:
            report["summary"] = f"deterministic only (vision QA unavailable: {vision_failed})"
        path = d.store.artifact_path(job, "qa_report.json")
        path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

        # auto-fix loop: send concrete issues back to the storyboard, bounded
        out: dict = {"qa_report": report,
                     "artifacts": _artifact_entry(state, d.store, "qa_report", path),
                     "stage_statuses": {"qa": "needs_review"},
                     "feedback": None, "review": None, "manual_edit": False}
        revs = dict(state.get("revisions") or {})
        if report["verdict"] == "fix" and revs.get("storyboard", 0) < d.settings.max_revisions:
            notes = "\n".join(f"- [{i.get('severity')}] {i.get('still','')}: {i.get('note','')}"
                              for i in report["issues"][:8])
            out["feedback"] = ("QA found these visual problems; adjust the scene layout/labels to fix "
                               f"them (shorten or move offending text):\n{notes}")
            revs["storyboard"] = revs.get("storyboard", 0) + 1
            out["revisions"] = revs
        return out
    return qa


def make_mux(d: Deps):
    def mux(state: JobState) -> dict:
        if _skipped(state, "mux"):
            return _skip_pass(state, "mux")
        from ..engine.mux import mux as do_mux
        job = state["job_id"]
        final = do_mux(d.store.artifact_path(job, "silent.mp4"),
                       d.store.artifact_path(job, "mix.wav"),
                       d.store.artifact_path(job, "final.mp4"), d.settings)
        return {"artifacts": _artifact_entry(state, d.store, "final", final),
                "stage_statuses": {"mux": "needs_review"}, "feedback": None, "review": None}
    return mux


def make_nodes(d: Deps) -> dict:
    return {"research": make_research(d), "script": make_script(d), "voice": make_voice(d),
            "storyboard": make_storyboard(d), "audio": make_audio(d), "render": make_render(d),
            "qa": make_qa(d), "mux": make_mux(d)}





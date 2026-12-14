"""Stage node factories. Each node produces artifacts, records hashes, and clears flags."""
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings
from ..engine.catalog import DEFAULT_PALETTE, Scene, SceneSpec, merge_palette, normalize_spec
from ..engine.qa import check_stills, vision_check_still
from ..engine.renderer import Renderer, dry_run_scene
from ..engine.synth import build_mix
from ..engine.timing import build_voice_track
from ..llm import LLMClient
from ..prompts import (AUDIO_SYSTEM, RESEARCH_SYSTEM, SCENE_REPAIR_SYSTEM,
                       SCRIPT_SYSTEM, STORYBOARD_SYSTEM, audio_user, facts_user,
                       scene_repair_user, script_revise_user, script_user,
                       storyboard_repair_user, storyboard_user)
from ..state import JobState
from ..store import JobStore
from ..utils import STAGE_ORDER, console
from .schemas import AudioSpec, FactsSpec, ScriptSpec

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
# The researcher works from several angles, not one raw-topic query: surprise
# material, myths to bust, mechanism, and relatable comparisons for the writer.
SEARCH_ANGLES = [
    "{t} surprising facts",
    "{t} misconceptions myths",
    "how does {t} work explained",
    "{t} size comparison everyday objects",
]


def web_search(topic: str, per_query: int = 5) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    # rotate engines across retries: the default backend throttles bursts, but
    # google/yahoo stay reachable (verified live during a duckduckgo block)
    backends = ("auto", "google", "yahoo")
    try:
        from ddgs import DDGS
        with DDGS() as d:
            for angle in SEARCH_ANGLES:
                q = angle.format(t=topic)
                found = None
                for backend in backends:
                    try:
                        found = d.text(q, max_results=per_query, backend=backend) or []
                        break
                    except Exception:  # noqa: BLE001 — throttled/empty engine, try the next
                        time.sleep(1.5)
                time.sleep(0.75)  # pace queries so we do not trigger throttling
                for r in found or []:
                    url = r.get("href", "")
                    if not url or url in seen:
                        continue
                    seen.add(url)
                    rows.append({"title": r.get("title", ""), "body": r.get("body", ""),
                                 "url": url, "query": q})
    except Exception:  # noqa: BLE001 — offline is fine, facts get flagged unverified
        return []
    return rows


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
            facts = d.llm.complete_json(RESEARCH_SYSTEM, facts_user(topic, snippets), FactsSpec)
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
        # self-healing dry-run: never let broken scene code reach render_video.
        # retry up to 3 times, feeding the exact dry-run errors back to the LLM.
        pal = dict(norm.get("palette") or DEFAULT_PALETTE)
        for repair in range(4):
            errors = []
            for i, sc in enumerate(norm["scenes"]):
                try:
                    dry_run_scene(sc, pal)
                except Exception as exc:  # noqa: BLE001 — collected and fed back
                    errors.append(f"Scene {i} failed dry-run: {type(exc).__name__}: {exc}")
            if not errors or repair == 3:
                if errors:
                    console.print("[red]storyboard:[/red] scenes still failing dry-run "
                                  "after 3 repairs — renderer will fall back to generic "
                                  "for those scenes")
                break
            console.print(f"[yellow]storyboard dry-run:[/yellow] {len(errors)} scene(s) "
                          f"failed — repair attempt {repair + 1}/3")
            user = storyboard_repair_user(topic, sentences, total, norm, errors)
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


def _scene_index(scenes: list[dict], t: float) -> int:
    idx = 0
    for i, sc in enumerate(scenes):
        if sc["start"] <= t:
            idx = i
    return idx


def _sentence_for(sentences: list[dict], t: float) -> str:
    for s in sentences:
        if s.get("t0", 0) <= t < s.get("t1", 0) or (s.get("t1", 0) == s.get("t0", 0) and abs(s.get("t0", 0) - t) < 1e-6):
            return s.get("text", "")
    if not sentences:
        return ""
    return min(sentences, key=lambda s: abs(s.get("t0", 0) - t)).get("text", "")


def make_qa(d: Deps):
    def qa(state: JobState) -> dict:
        if _skipped(state, "qa"):
            return _skip_pass(state, "qa")
        job = state["job_id"]
        manifest = json.loads((d.store.artifacts_dir(job) / "stills" / "manifest.json").read_text())
        still_paths = [d.store.artifacts_dir(job) / "stills" / f for f in manifest["files"]]
        w, h, fps = d.settings.dims(state.get("tiny", False))
        cap_texts = [s.get("text", "") for s in ((state.get("script") or {}).get("sentences") or [])]
        det = check_stills(still_paths, w, h, captions=cap_texts)

        # per-scene vision QA + targeted auto-repair (best-effort, bounded)
        vision_failed = None
        repairs: list[dict] = []
        remaining: list[tuple] = []
        spec = state.get("scene_spec") or {}
        scenes = spec.get("scenes") or []
        sentences = (state.get("timings") or {}).get("sentences") or []
        r = None
        if d.settings.qa_vision and scenes and still_paths:
            try:
                r = Renderer(spec, (state.get("timings") or {}).get("words", []), w, h, fps)
                stills_dir = d.store.artifacts_dir(job) / "stills"
                check_idx = list(range(len(still_paths)))  # round 1: every still
                for round_no in range(2):  # cap: 2 repair rounds, then ship
                    failures = []
                    for k in check_idx:
                        t_mid, spath = manifest["times"][k], still_paths[k]
                        scene_idx = _scene_index(scenes, t_mid)
                        if scene_idx >= len(scenes):
                            continue
                        try:
                            vis = vision_check_still(d.llm, spath, _sentence_for(sentences, t_mid))
                        except Exception as exc:  # noqa: BLE001 — one bad call must not kill QA
                            if not vision_failed:
                                vision_failed = str(exc)[:120]
                            continue
                        det_notes = [i["note"] for i in det["issues"]
                                     if i["still"] == spath.name and i["severity"] == "high"]
                        if vis["pass"] and not det_notes:
                            continue
                        critique = vis["critique"] or "; ".join(det_notes)
                        failures.append((k, scene_idx, spath, _sentence_for(sentences, t_mid), critique))
                    remaining = failures
                    if not failures:
                        break
                    console.print(f"[yellow]vision QA:[/yellow] {len(failures)} scene(s) "
                                  f"failed — repair round {round_no + 1}/2")
                    check_idx = []
                    for k, scene_idx, spath, sent, critique in failures:
                        try:
                            fixed = d.llm.complete_json(
                                SCENE_REPAIR_SYSTEM, scene_repair_user(sent, scenes[scene_idx], critique), Scene)
                            nd = fixed.model_dump()
                            nd["start"] = scenes[scene_idx]["start"]   # never shift cuts
                            nd["end"] = scenes[scene_idx]["end"]
                            dry_run_scene(nd, spec.get("palette") or {})
                        except Exception as exc:  # noqa: BLE001 — one bad repair shouldn't kill QA
                            repairs.append({"scene": scene_idx, "ok": False,
                                            "error": str(exc)[:160]})
                            continue
                        scenes[scene_idx] = nd
                        r.render_still(manifest["times"][k], spath)
                        manifest["sha256"][k] = d.store.record_artifact(
                            state, f"still_{k}", spath)["sha256"]
                        repairs.append({"scene": scene_idx, "ok": True, "still": spath.name,
                                        "critique": critique[:200]})
                        check_idx.append(k)  # re-check only the repaired stills
                    det = check_stills(still_paths, w, h, captions=cap_texts)
                if repairs:
                    manifest_path = stills_dir / "manifest.json"
                    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
                    spec_path = d.store.artifact_path(job, "scene_spec.json")
                    _save_prev(state, "scene_spec", spec_path)
                    spec_path.write_text(json.dumps(spec, indent=1, ensure_ascii=False),
                                         encoding="utf-8")
                    r.render_video(d.store.artifact_path(job, "silent.mp4"), d.settings.ffmpeg)
            except Exception as exc:  # noqa: BLE001 — vision QA is best-effort
                vision_failed = str(exc)[:120]

        still_broken = bool(remaining) or any(not rp.get("ok") for rp in repairs)
        verdict = "pass" if det["ok"] and not still_broken else "fix"
        if repairs:
            ok_repairs = sum(1 for rp in repairs if rp.get("ok"))
            summary = (f"deterministic + vision QA; auto-repaired {ok_repairs}/{len(repairs)} "
                       f"scene(s) in place"
                       + (f"; {len(remaining)} scene(s) still failing after cap" if remaining else ""))
        elif vision_failed:
            summary = f"deterministic only (vision QA unavailable: {vision_failed})"
        else:
            summary = "deterministic + vision QA passed" if d.settings.qa_vision else "deterministic checks only"
        report = {"verdict": verdict, "summary": summary, "issues": det["issues"],
                  "repairs": repairs, "deterministic": det}
        path = d.store.artifact_path(job, "qa_report.json")
        path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

        # auto-fix loop: send concrete issues back to the storyboard, bounded
        out: dict = {"qa_report": report,
                     "artifacts": _artifact_entry(state, d.store, "qa_report", path),
                     "stage_statuses": {"qa": "needs_review"},
                     "feedback": None, "review": None, "manual_edit": False}
        if repairs:
            out["scene_spec"] = spec
            out["artifacts"]["scene_spec"] = d.store.record_artifact(
                state, "scene_spec", d.store.artifact_path(job, "scene_spec.json"))
            out["artifacts"]["silent"] = d.store.record_artifact(
                state, "silent", d.store.artifact_path(job, "silent.mp4"))
        revs = dict(state.get("revisions") or {})
        if report["verdict"] == "fix" and revs.get("storyboard", 0) < d.settings.max_revisions:
            notes = "\n".join(f"- [{i.get('severity')}] {i.get('still','')}: {i.get('note','')}"
                              for i in report["issues"][:8])
            notes += "\n".join(f"- [vision] scene {rp.get('scene')}: {rp.get('critique') or rp.get('error', '')}"
                               for rp in repairs[-4:])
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





"""Stage node factories. Each node produces artifacts, records hashes, and clears flags."""
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .. import telemetry
from ..config import Settings
from ..engine.catalog import (DEFAULT_PALETTE, Scene, SceneSpec, merge_palette,
                              normalize_spec, snap_whips)
from ..engine.qa import vision_check_still
from ..engine.renderer import Renderer, dry_run_scene
from ..engine.synth import build_mix
from ..engine.timing import build_voice_track
from ..llm import LLMClient
from ..prompts import (AUDIO_SYSTEM, RESEARCH_SYSTEM, SCENE_CODE_SYSTEM,
                       SCRIPT_SYSTEM, SHOTLIST_SYSTEM, SHOT_REVISE_SYSTEM,
                       audio_user, facts_user, scene_code_user, shot_list_user,
                       shot_revise_user, script_revise_user, script_user)
from ..state import JobState
from ..store import JobStore
from ..utils import STAGE_ORDER, console
from .schemas import AudioSpec, FactsSpec, SceneCode, ScenePlan, ScriptSpec, Shot

PRIMARY_ARTIFACT = {"research": "facts", "script": "script", "voice": "words",
                    "shot_list": "shot_plan", "storyboard": "scene_spec",
                    "audio": "audio_spec", "render": "stills", "qa": "qa_report",
                    "encode": "silent", "mux": "final"}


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

TAVILY_URL = "https://api.tavily.com/search"
EXA_URL = "https://api.exa.ai/search"
DDGS_BUDGET_S = 25.0  # keyless fallback: total wall clock across all angles


def _search_topic(topic: str) -> str:
    """Strip trailing punctuation so a 'what happens if...?' topic reads well in queries."""
    return topic.strip().rstrip("?.!").strip()


def _tavily_rows(topic: str, per_query: int, api_key: str,
                 depth: str = "basic") -> list[dict]:
    """Tavily search (LLM-ready snippets, no scraping). Returns [] on any failure."""
    rows: list[dict] = []
    seen: set[str] = set()
    if not api_key:
        return rows
    try:
        import httpx
    except Exception:  # noqa: BLE001 - httpx is a runtime dep; fail soft anyway
        return rows
    with httpx.Client(timeout=40, follow_redirects=True) as client:
        for angle in SEARCH_ANGLES:
            q = angle.format(t=_search_topic(topic))
            t0 = time.time()
            for attempt in range(2):
                try:
                    resp = client.post(
                        TAVILY_URL,
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={"query": q, "search_depth": depth,
                              "max_results": per_query, "topic": "general",
                              "include_answer": False, "include_raw_content": False},
                    )
                    if resp.status_code in (429, 432, 433, 434) and attempt == 0:
                        time.sleep(2.0)  # rate/plan limit: back off once
                        continue
                    resp.raise_for_status()
                    results = resp.json().get("results") or []
                    telemetry.log_event("search", stage="research", provider="tavily",
                                        query=q, results=len(results),
                                        duration_s=round(time.time() - t0, 2))
                    for r in results:
                        url = r.get("url", "")
                        if not url or url in seen:
                            continue
                        seen.add(url)
                        rows.append({"title": r.get("title", ""),
                                     "body": r.get("content", ""), "url": url, "query": q})
                    break
                except Exception as exc:  # noqa: BLE001 - one bad query keeps the rest
                    telemetry.log_event("search", stage="research", provider="tavily",
                                        query=q, ok=False, error=str(exc)[:200],
                                        duration_s=round(time.time() - t0, 2))
                    if attempt == 0:
                        time.sleep(1.5)
    return rows


def _exa_rows(topic: str, per_query: int, api_key: str) -> list[dict]:
    """Exa search (semantic, page text included). Backup when Tavily fails."""
    rows: list[dict] = []
    seen: set[str] = set()
    if not api_key:
        return rows
    try:
        import httpx
    except Exception:  # noqa: BLE001
        return rows
    with httpx.Client(timeout=40, follow_redirects=True) as client:
        for angle in SEARCH_ANGLES:
            q = angle.format(t=_search_topic(topic))
            t0 = time.time()
            for attempt in range(2):
                try:
                    resp = client.post(
                        EXA_URL,
                        headers={"x-api-key": api_key},
                        json={"query": q, "type": "lite", "numResults": per_query,
                              "contents": {"text": {"maxCharacters": 1200}}},
                    )
                    if resp.status_code in (429, 402) and attempt == 0:
                        time.sleep(2.0)  # rate/credit limit: back off once
                        continue
                    resp.raise_for_status()
                    results = resp.json().get("results") or []
                    telemetry.log_event("search", stage="research", provider="exa",
                                        query=q, results=len(results),
                                        duration_s=round(time.time() - t0, 2))
                    for r in results:
                        url = r.get("url", "")
                        if not url or url in seen:
                            continue
                        seen.add(url)
                        body = r.get("text") or " ".join(r.get("highlights") or [])
                        rows.append({"title": r.get("title", ""), "body": body,
                                     "url": url, "query": q})
                    break
                except Exception as exc:  # noqa: BLE001 - one bad query keeps the rest
                    telemetry.log_event("search", stage="research", provider="exa",
                                        query=q, ok=False, error=str(exc)[:200],
                                        duration_s=round(time.time() - t0, 2))
                    if attempt == 0:
                        time.sleep(1.5)
    return rows


def _ddgs_rows(topic: str, per_query: int) -> list[dict]:
    """Keyless fallback. ddgs 9 names engines (google no longer exists)."""
    rows: list[dict] = []
    seen: set[str] = set()
    try:
        from ddgs import DDGS
    except Exception:  # noqa: BLE001 - optional fallback
        return rows
    deadline = time.monotonic() + DDGS_BUDGET_S
    with DDGS(timeout=6) as d:
        for angle in SEARCH_ANGLES:
            if time.monotonic() > deadline:
                break
            q = angle.format(t=_search_topic(topic))
            t0 = time.time()
            try:
                found = d.text(q, max_results=per_query) or []
                telemetry.log_event("search", stage="research", provider="ddgs",
                                    query=q, results=len(found),
                                    duration_s=round(time.time() - t0, 2))
            except Exception as exc:  # noqa: BLE001 - throttled/offline, try the next angle
                telemetry.log_event("search", stage="research", provider="ddgs",
                                    query=q, ok=False, error=str(exc)[:160],
                                    duration_s=round(time.time() - t0, 2))
                continue
            for r in found:
                url = r.get("href", "")
                if not url or url in seen:
                    continue
                seen.add(url)
                rows.append({"title": r.get("title", ""), "body": r.get("body", ""),
                             "url": url, "query": q})
    return rows


def web_search(topic: str, per_query: int = 5, api_key: str | None = None,
               exa_key: str | None = None, depth: str = "basic") -> list[dict]:
    """Research snippets: Tavily -> Exa -> keyless ddgs. [] when offline."""
    import os

    if os.environ.get("ANIM_SEARCH_OFFLINE"):
        return []
    if api_key is None:
        api_key = os.environ.get("TAVILY_API_KEY", "")
    if exa_key is None:
        exa_key = os.environ.get("EXA_API_KEY", "")
    rows = _tavily_rows(topic, per_query, api_key, depth) if api_key else []
    provider = "tavily"
    if not rows:
        rows = _exa_rows(topic, per_query, exa_key) if exa_key else []
        provider = "exa"
    if not rows:
        rows = _ddgs_rows(topic, per_query)
        provider = "ddgs" if rows else "none"
    telemetry.log_event("search", stage="research", provider=provider,
                        total=len(rows), queries=len(SEARCH_ANGLES))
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
            snippets = web_search(topic, api_key=d.settings.tavily_api_key,
                                  exa_key=d.settings.exa_api_key,
                                  depth=d.settings.tavily_search_depth)
            facts = d.llm.complete_json(RESEARCH_SYSTEM, facts_user(topic, snippets), FactsSpec)
            event = {"snippets": len(snippets), "claims": len(facts.claims),
                     "verified": facts.verified}
            if not snippets:
                event["warning"] = "no web snippets (search offline or failed)"
            telemetry.log_event("info", stage="research", **event)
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


def _tile_times(scenes: list[dict], total: float) -> list[dict]:
    """Tile planned shots onto a contiguous [0, total] timeline (dict twin of normalize_spec)."""
    scenes = sorted(scenes, key=lambda s: s["start"])
    scenes[0]["start"] = 0.0
    min_dur = 0.3
    for a, b in zip(scenes, scenes[1:]):
        a["end"] = max(a["end"], b["start"])  # close gaps
        b["start"] = a["end"]
    for s in scenes:
        if s["end"] <= s["start"] + min_dur:
            s["end"] = s["start"] + min_dur
    scenes[-1]["end"] = total
    for i in range(len(scenes) - 1, -1, -1):
        sc = scenes[i]
        if sc["end"] - sc["start"] < min_dur:
            sc["start"] = max(0.0, sc["end"] - min_dur)
        if i > 0:
            scenes[i - 1]["end"] = sc["start"]
    return scenes


def _sentences_in_range(sentences: list[dict], start: float, end: float) -> list[str]:
    if not sentences:
        return []
    hit = [s.get("text", "") for s in sentences
           if s.get("t0", 0) < end and s.get("t1", 0) > start]
    if hit:
        return hit
    nearest = min(sentences, key=lambda s: abs(s.get("t0", 0) - start))
    return [nearest.get("text", "")]


def _fallback_scene(shot: dict, sentence: str) -> dict:
    """Deterministic, guaranteed-safe scene used when a shot's code cannot be repaired."""
    label = (sentence or shot.get("brief") or "the story continues").strip()[:40].replace('"', "'")
    code = (
        "def draw(ctx, t, lt, dur, p, pal, h):\n"
        f"    h.draw_bg(ctx, {shot['bg']!r})\n"
        "    g = h.lerp(0.65, 1.0, h.ease_out_back(p))\n"
        "    ctx.set_source_rgba(*h.C(pal['accent'])[:3], 0.9)\n"
        "    ctx.arc(540, 720, 210 * g, 0, 6.2832)\n"
        "    ctx.fill()\n"
        "    h.character(ctx, 540, 1120, 0.9 + 0.04 * h.math.sin(t * 2.2),\n"
        "                body=h.C(pal['cool']), face={'eyes': 'wide', 'mouth': 'o'})\n"
        f"    h.text(ctx, {label!r}, 540, 330, 46, (1, 1, 1, 0.92))\n")
    return {"type": "custom", "start": shot["start"], "end": shot["end"],
            "bg": shot["bg"], "code": code}


def _match_prev_scenes(old_scenes: list[dict], shots: list[dict]) -> dict[int, str]:
    """Map each planned shot to the old scene that overlaps it most (for revision continuity)."""
    out: dict[int, str] = {}
    for i, shot in enumerate(shots):
        best, best_ov = None, 0.0
        for sc in old_scenes:
            ov = min(shot["end"], sc.get("end", 0)) - max(shot["start"], sc.get("start", 0))
            if ov > best_ov:
                best, best_ov = sc, ov
        if best is not None and best_ov > 0 and best.get("code"):
            out[i] = best["code"]
    return out


def make_shot_list(d: Deps):
    """Visual plan: one LLM call for the whole reel, or one targeted call per scene
    whose CONCEPT the vision critic rejected (shot_plan.json[i] only)."""
    def shot_list(state: JobState) -> dict:
        if _skipped(state, "shot_list"):
            return _skip_pass(state, "shot_list")
        job = state["job_id"]
        timings = state.get("timings") or {}
        sentences = timings.get("sentences", [])
        total = float(state.get("duration") or timings.get("duration", 10.0))
        feedback = state.get("feedback")
        plan_dict = state.get("shot_plan")
        concept = sorted(set(state.get("concept_scenes") or []))

        if concept and plan_dict:
            # targeted concept repair: keep every passing shot byte-for-byte
            directives = state.get("scene_directives") or {}
            scenes = [dict(s) for s in plan_dict["scenes"]]

            def revise(i: int):
                telemetry.bind_job(d.store.dir(job))
                try:
                    old = scenes[i]
                    lines = _sentences_in_range(sentences, old["start"], old["end"])
                    user = shot_revise_user(state["topic"], i, old,
                                            directives.get(i, ""), lines, total)
                    new = d.llm.complete_json(SHOT_REVISE_SYSTEM, user, Shot).model_dump()
                    new["start"], new["end"] = old["start"], old["end"]  # timing frozen
                    return i, new, None
                except Exception as exc:  # noqa: BLE001 — keep the old concept on failure
                    return i, None, f"{type(exc).__name__}: {exc}"
                finally:
                    telemetry.unbind_job()

            with ThreadPoolExecutor(max_workers=min(4, len(concept))) as ex:
                results = list(ex.map(revise, concept))
            for i, new, err in results:
                if new is None:
                    console.print(f"[yellow]shot_list:[/yellow] scene {i} concept revision "
                                  f"failed ({err}) — keeping the old shot")
                    telemetry.log_event("error", stage="shot_list",
                                        error=f"scene {i} concept revision failed: {err}")
                    continue
                scenes[i] = new
            plan_dict = {**plan_dict, "scenes": scenes}
            telemetry.log_event("info", stage="shot_list", revised=len(concept))
        else:
            user = shot_list_user(state["topic"], sentences, total)
            if feedback:
                user += (f"\n\nThe human reviewer rejected the previous plan and says:\n"
                         f"\"\"\"{feedback}\"\"\"\nApply the feedback and reply again.")
            if plan_dict:
                user += ("\n\nPrevious shot plan JSON (revise it):\n"
                         + json.dumps(plan_dict, ensure_ascii=False))
            plan = d.llm.complete_json(SHOTLIST_SYSTEM, user, ScenePlan)
            scenes = _tile_times([s.model_dump() for s in plan.scenes], total)
            cuts = [round(s["start"], 3) for s in scenes][1:]
            plan_dict = {"title": plan.title, "scenes": scenes,
                         "whips": snap_whips(plan.whips, cuts), "palette": plan.palette}
            telemetry.log_event("info", stage="shot_list", shots=len(scenes),
                                whips=len(plan_dict["whips"]))

        path = d.store.artifact_path(job, "shot_plan.json")
        _save_prev(state, "shot_plan", path)
        path.write_text(json.dumps(plan_dict, indent=1, ensure_ascii=False), encoding="utf-8")
        revs = dict(state.get("revisions") or {})
        if feedback:
            revs["shot_list"] = revs.get("shot_list", 0) + 1
        return {"shot_plan": plan_dict,
                "artifacts": _artifact_entry(state, d.store, "shot_plan", path),
                "stage_statuses": {"shot_list": "approved"}, "revisions": revs,
                "manual_edit": False, "feedback": None, "review": None}
    return shot_list


def _gen_scene_code(d: Deps, state: JobState, pal: dict, shot: dict, index: int,
                    total: float, previous_code: str, critique: str | None = None):
    """Generate, validate and dry-run ONE scene's code, retrying with the exact
    error. Returns (scene, error, attempts_used); scene is None when all attempts fail."""
    sentences = (state.get("timings") or {}).get("sentences") or []
    lines = _sentences_in_range(sentences, shot["start"], shot["end"])
    if critique is None:
        critique = state.get("feedback") or ""
    user = scene_code_user(state["topic"], index, shot, lines, total,
                           previous_code=previous_code, critique=critique)
    err = ""
    for attempt in range(3):
        try:
            out = d.llm.complete_json(SCENE_CODE_SYSTEM, user, SceneCode)
            scene = {"type": "custom", "start": shot["start"], "end": shot["end"],
                     "bg": shot["bg"], "code": out.code}
            Scene.model_validate(scene)  # static sandbox rules
            dry_run_scene(scene, pal)    # runtime check on a scratch surface
            return scene, None, attempt + 1
        except Exception as exc:  # noqa: BLE001 — collected and fed back
            err = f"{type(exc).__name__}: {exc}"
            user += (f"\n\nYour previous code for this shot failed: {err}\n"
                     "Fix it and reply again with ONLY {\"code\": str}.")
    return None, err, 3


def make_storyboard(d: Deps):
    """Turn the shot plan into per-scene drawing code — one parallel LLM call per
    shot, each with its own dry-run repair loop. On a QA revision, only the targeted
    scenes are rewritten; every passing scene keeps its code byte-for-byte.

    No human gate: the human judges rendered stills at the QA gate, never code."""
    def storyboard(state: JobState) -> dict:
        if _skipped(state, "storyboard"):
            return _skip_pass(state, "storyboard")
        job = state["job_id"]
        timings = state.get("timings") or {}
        total = float(state.get("duration") or timings.get("duration", 10.0))
        path = d.store.artifact_path(job, "scene_spec.json")
        targets = sorted(set(state.get("target_scenes") or []))
        concept = set(state.get("concept_scenes") or [])
        directives = state.get("scene_directives") or {}
        if state.get("manual_edit"):
            norm = normalize_spec(
                SceneSpec.model_validate(json.loads(path.read_text(encoding="utf-8"))))
            merge_palette(norm)
            code_repairs = fallbacks = 0
        else:
            plan = state.get("shot_plan")
            if not plan:
                raise RuntimeError("storyboard stage requires shot_plan (shot_list must run first)")
            pal = dict(DEFAULT_PALETTE)
            pal.update(plan.get("palette") or {})
            shots = plan["scenes"]
            old = (state.get("scene_spec") or {}).get("scenes") or []
            targeted = bool(targets) and len(old) == len(shots)
            idxs = targets if targeted else list(range(len(shots)))
            prev_by_index = _match_prev_scenes(old, shots) if old else {}

            def work(i: int):
                telemetry.bind_job(d.store.dir(job))
                try:
                    # a concept rebuild starts from scratch; a code fix sees the old code
                    previous = "" if i in concept else prev_by_index.get(i, "")
                    crit = directives.get(i) if targeted else None
                    return _gen_scene_code(d, state, pal, shots[i], i, total,
                                           previous, critique=crit)
                finally:
                    telemetry.unbind_job()

            with ThreadPoolExecutor(max_workers=min(4, len(idxs))) as ex:
                results = list(ex.map(work, idxs))

            scenes = [dict(s) for s in old] if targeted else [None] * len(shots)
            code_repairs = fallbacks = 0
            for i, (scene, err, attempts) in zip(idxs, results):
                code_repairs += attempts - 1
                if scene is not None:
                    scenes[i] = scene
                    continue
                fallbacks += 1
                console.print(f"[red]storyboard:[/red] scene {i} still failing after "
                              f"3 code attempts ({err}) — using safe fallback")
                telemetry.log_event("error", stage="storyboard",
                                    error=f"scene {i} fallback: {err}")
                sentences = timings.get("sentences", [])
                scenes[i] = _fallback_scene(shots[i],
                                            "\n".join(_sentences_in_range(
                                                sentences, shots[i]["start"], shots[i]["end"])))
            spec = SceneSpec.model_validate({"title": plan.get("title") or state["topic"],
                                             "total": total, "scenes": scenes,
                                             "whips": plan.get("whips", []),
                                             "palette": plan.get("palette") or {}})
            norm = normalize_spec(spec)
            merge_palette(norm)

        telemetry.log_event("info", stage="storyboard", scenes=len(norm["scenes"]),
                            code_repairs=code_repairs, fallbacks=fallbacks,
                            targeted=targets or None)
        _save_prev(state, "scene_spec", path)
        path.write_text(json.dumps(norm, indent=1, ensure_ascii=False), encoding="utf-8")
        revs = dict(state.get("revisions") or {})
        if state.get("feedback"):
            revs["storyboard"] = revs.get("storyboard", 0) + 1
        # keep target_scenes for the render stage; clear the per-scene instructions
        out = {"scene_spec": norm,
               "artifacts": _artifact_entry(state, d.store, "scene_spec", path),
               "stage_statuses": {"storyboard": "approved"}, "revisions": revs,
               "concept_scenes": [], "scene_directives": {},
               "manual_edit": False, "feedback": None, "review": None}
        if not targets:
            out["target_scenes"] = []
        return out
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
        # audio depends only on timing structure, not on scene drawing code: when a
        # visual-only fix re-runs the storyboard, reuse the existing spec + mix
        inputs_sha = hashlib.sha256(json.dumps(
            {"sentences": sentences, "cuts": cuts, "whips": whips, "total": round(total, 3)},
            ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        mix_entry = (state.get("artifacts") or {}).get("mix")
        if (state.get("audio_inputs_sha") == inputs_sha and not state.get("feedback")
                and not state.get("manual_edit") and state.get("redo_from") != "audio"
                and mix_entry and Path(mix_entry["path"]).exists()):
            telemetry.log_event("info", stage="audio", reused=True)
            console.print("[dim]audio:[/dim] cuts/whips unchanged — reusing existing mix")
            return {"audio_inputs_sha": inputs_sha, "stage_statuses": {"audio": "reused"},
                    "manual_edit": False, "feedback": None, "review": None}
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
        return {"artifacts": arts, "audio_inputs_sha": inputs_sha,
                "stage_statuses": {"audio": "needs_review"},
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
        for pat in ("qa_*.png", "preview_*.png", "previews.json"):
            for old in stills_dir.glob(pat):
                old.unlink()
        scenes = spec["scenes"]
        manifest_path = stills_dir / "manifest.json"
        prev = {}
        if manifest_path.exists():
            try:
                prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                prev = {}
        prev_ok = (len(prev.get("files", [])) == len(scenes)
                   and list(prev.get("scenes", [])) == list(range(len(scenes))))
        targets = sorted(set(state.get("target_scenes") or []))

        files, times, shas = [], [], []
        for i, sc in enumerate(scenes):
            name = f"scene_{i:02d}.png"
            mid = round(min((sc["start"] + sc["end"]) / 2, spec["total"] - 0.05), 2)
            path = stills_dir / name
            # a targeted QA revision re-renders only the failing scenes
            if prev_ok and targets and i not in targets and path.exists():
                shas.append(prev["sha256"][i])
            else:
                p = r.render_still(mid, path)
                shas.append(d.store.record_artifact(state, f"still_{i}", p)["sha256"])
            files.append(name)
            times.append(mid)
        manifest = {"scenes": list(range(len(scenes))), "times": times,
                    "files": files, "sha256": shas}
        manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        telemetry.log_event("info", stage="render", width=w, height=h, fps=fps,
                            stills=len(files), rerendered=targets or "all")
        arts = _artifact_entry(state, d.store, "stills", manifest_path)
        return {"artifacts": arts, "stage_statuses": {"render": "needs_review"},
                "manual_edit": False, "feedback": None, "review": None}
    return render


def make_encode(d: Deps):
    """Encode silent.mp4 exactly once, after QA has signed off on the stills."""
    def encode(state: JobState) -> dict:
        if _skipped(state, "encode"):
            return _skip_pass(state, "encode")
        job = state["job_id"]
        spec = state.get("scene_spec")
        timings = state.get("timings") or {}
        if not spec:
            raise RuntimeError("encode stage requires scene_spec")
        w, h, fps = d.settings.dims(state.get("tiny", False))
        r = Renderer(spec, timings.get("words", []), w, h, fps)
        silent = r.render_video(d.store.artifact_path(job, "silent.mp4"), d.settings.ffmpeg)
        telemetry.log_event("info", stage="encode", width=w, height=h, fps=fps,
                            frames=int(round(spec["total"] * fps)),
                            mp4_bytes=silent.stat().st_size)
        arts = _artifact_entry(state, d.store, "silent", silent)
        return {"artifacts": arts, "stage_statuses": {"encode": "approved"},
                "manual_edit": False, "feedback": None, "review": None}
    return encode


def _sentence_for(sentences: list[dict], t: float) -> str:
    for s in sentences:
        if s.get("t0", 0) <= t < s.get("t1", 0) or (s.get("t1", 0) == s.get("t0", 0) and abs(s.get("t0", 0) - t) < 1e-6):
            return s.get("text", "")
    if not sentences:
        return ""
    return min(sentences, key=lambda s: abs(s.get("t0", 0) - t)).get("text", "")


def make_qa(d: Deps):
    """Vision critic. Inspects one still per scene and writes qa_report.json.

    It NEVER writes code. Each failing scene gets a scope:
    - "code"    -> storyboard rewrites that scene's PyCairo code
    - "concept" -> shot_list replaces that scene's brief first, then storyboard draws it
    """
    def qa(state: JobState) -> dict:
        if _skipped(state, "qa"):
            return _skip_pass(state, "qa")
        job = state["job_id"]
        stills_dir = d.store.artifacts_dir(job) / "stills"
        manifest_path = stills_dir / "manifest.json"
        if not manifest_path.exists():
            raise RuntimeError("qa stage requires rendered stills (run render first)")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files") or []
        times = manifest.get("times") or []
        scene_ids = manifest.get("scenes") or list(range(len(files)))
        plan = ((state.get("shot_plan") or {}).get("scenes") or [])
        sentences = (state.get("timings") or {}).get("sentences") or []
        rounds = int(state.get("qa_rounds") or 0)

        issues: list[dict] = []
        unchecked: list[str] = []
        for k, fname in enumerate(files):
            idx = int(scene_ids[k]) if k < len(scene_ids) else k
            t = float(times[k]) if k < len(times) else 0.0
            brief = plan[idx].get("brief", "") if idx < len(plan) else ""
            sentence = _sentence_for(sentences, t)
            try:
                vis = vision_check_still(d.llm, stills_dir / fname, brief, sentence, idx)
            except Exception as exc:  # noqa: BLE001 — one bad call must not kill QA
                unchecked.append(f"{fname}: {str(exc)[:120]}")
                telemetry.log_event("error", stage="qa",
                                    error=f"vision check failed on {fname}: {str(exc)[:200]}")
                continue
            if vis["pass"]:
                continue
            issues.append({"scene": idx, "scope": vis["scope"],
                           "instruction": vis["critique"] or f"scene {idx} failed vision QA"})

        verdict = "fix" if issues else "pass"
        can_loop = verdict == "fix" and rounds < d.settings.qa_max_rounds
        if verdict == "pass":
            summary = "all scenes passed vision QA" if not unchecked else (
                f"passed ({len(unchecked)} vision check(s) unavailable)")
        elif can_loop:
            summary = (f"round {rounds + 1}: {len(issues)} scene(s) need work; "
                       f"routing back to the owner")
        else:
            summary = (f"round {rounds + 1}: {len(issues)} scene(s) still failing after "
                       f"{d.settings.qa_max_rounds} auto rounds — human review")
        if unchecked:
            summary += f"; {len(unchecked)} check(s) unavailable"

        report = {"verdict": verdict, "summary": summary, "round": rounds + 1,
                  "issues": issues, "unchecked": unchecked}
        telemetry.log_event("info", stage="qa", verdict=verdict, round=rounds + 1,
                            issues=len(issues), unchecked=len(unchecked))
        path = d.store.artifact_path(job, "qa_report.json")
        path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

        out: dict = {"qa_report": report,
                     "artifacts": _artifact_entry(state, d.store, "qa_report", path),
                     "stage_statuses": {"qa": "needs_review"},
                     "feedback": None, "review": None, "manual_edit": False}
        if can_loop:
            out["qa_rounds"] = rounds + 1
            out["target_scenes"] = sorted({i["scene"] for i in issues})
            out["concept_scenes"] = sorted(
                {i["scene"] for i in issues if i["scope"] == "concept"})
            out["scene_directives"] = {i["scene"]: i["instruction"] for i in issues}
        else:
            out["qa_rounds"] = 0 if verdict == "pass" else rounds
            out["target_scenes"] = []
            out["concept_scenes"] = []
            out["scene_directives"] = {}
        return out
    return qa


def make_mux(d: Deps):
    def mux(state: JobState) -> dict:
        if _skipped(state, "mux"):
            return _skip_pass(state, "mux")
        from ..engine.mux import av_check, mux as do_mux
        job = state["job_id"]
        final = do_mux(d.store.artifact_path(job, "silent.mp4"),
                       d.store.artifact_path(job, "mix.wav"),
                       d.store.artifact_path(job, "final.mp4"), d.settings)
        # pre-delivery A/V gate: duration agreement, non-silence, loudness report
        check = av_check(d.store.artifact_path(job, "silent.mp4"),
                         d.store.artifact_path(job, "mix.wav"), final, d.settings)
        check_path = d.store.artifact_path(job, "mux_check.json")
        check_path.write_text(json.dumps(check, indent=1, ensure_ascii=False), encoding="utf-8")
        telemetry.log_event("info", stage="mux", delta_s=check["delta_s"], lufs=check["lufs"],
                            ok=check["ok"])
        if check["loudness_warn"]:
            console.print(f"[yellow]mux:[/yellow] {check['loudness_warn']}")
        arts = _artifact_entry(state, d.store, "final", final)
        arts.update(_artifact_entry(state, d.store, "mux_check", check_path))
        return {"artifacts": arts, "stage_statuses": {"mux": "needs_review"},
                "feedback": None, "review": None}
    return mux


def make_nodes(d: Deps) -> dict:
    return {"research": make_research(d), "script": make_script(d), "voice": make_voice(d),
            "shot_list": make_shot_list(d), "storyboard": make_storyboard(d),
            "audio": make_audio(d), "render": make_render(d), "qa": make_qa(d),
            "encode": make_encode(d), "mux": make_mux(d)}





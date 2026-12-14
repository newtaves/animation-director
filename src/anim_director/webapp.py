"""Review web app: dashboard + per-gate review pages over the same LangGraph state."""
import json
import logging
import threading
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .cli import get_settings
from .review import STAGE_ARTIFACTS, STAGE_TITLES
from .runner import Runner
from .store import JobStore
from .utils import STAGE_ORDER, console

app = FastAPI(title="anim-director review", docs_url=None, redoc_url=None)
templates = Jinja2Templates(directory=str(Path(__file__).parent / "web"))
_running: set[str] = set()


class _ProactorNoiseFilter(logging.Filter):
    """Drop the cosmetic WinError 10054 traceback asyncio logs on Windows when
    browsers abort media/poll connections mid-stream (known proactor artifact)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if "_call_connection_lost" in record.getMessage():
            return False
        exc = record.exc_info
        if exc and isinstance(exc[1], ConnectionResetError):
            return False
        return True


for _name in ("asyncio", "uvicorn", "uvicorn.error", "uvicorn.access"):
    logging.getLogger(_name).addFilter(_ProactorNoiseFilter())


def _settings():
    """Allow tests to override settings via app.state.settings."""
    if getattr(app.state, "settings", None) is not None:
        return app.state.settings
    return get_settings()


def _store() -> JobStore:
    return JobStore(_settings())


def _runner() -> Runner:
    return Runner(_store(), _settings())


def _live_running(store: JobStore, job_id: str) -> bool:
    """True only if a run is genuinely in flight (this process, or a CLI process
    holding a fresh lock) — a stale 'running' registry entry must not hide the UI."""
    if job_id in _running:
        return True
    reg = store.registry()["jobs"].get(job_id, {})
    return reg.get("status") == "running" and store.is_locked(job_id)


def _ensure_healed(job_id: str) -> None:
    """Recover a crashed run: re-attach a pending gate review from the checkpoint
    (fixing the registry), or mark the job interrupted if it died mid-stage."""
    store = _store()
    if job_id in _running or store.is_locked(job_id):
        return
    reg = store.registry()["jobs"].get(job_id, {})
    if reg.get("status") != "running":
        return
    _runner().ensure_recovered(job_id)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    store = _store()
    jobs = []
    for entry in store.list_jobs():
        jid = entry.get("job_id", "")
        if not jid or not store.exists(jid):
            continue
        job = {"id": jid, **entry, "running": jid in _running}
        if store.exists(jid):
            state = store.load_state(jid)
            job["review_stage"] = (state.get("review") or {}).get("stage")
            job["finished"] = bool(state.get("finished"))
        jobs.append(job)
    return templates.TemplateResponse(request, "index.html", {"jobs": jobs})


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job_id: str):
    store = _store()
    if not store.exists(job_id):
        raise HTTPException(404, "unknown job")
    _ensure_healed(job_id)
    state = store.load_state(job_id)
    review = state.get("review")
    contents: dict[str, str] = {}
    still_files: list[str] = []
    if review:
        for a in review.get("artifacts", []):
            if a["kind"] == "json":
                p = Path(a["path"])
                contents[a["name"]] = p.read_text(encoding="utf-8") if p.exists() else ""
            elif a["kind"] == "images":
                mf = Path(a["path"])
                if mf.exists():
                    still_files = json.loads(mf.read_text()).get("files", [])
    return templates.TemplateResponse(request, "job.html", {
        "job_id": job_id,
        "state": state,
        "stages": STAGE_ORDER,
        "stage_titles": STAGE_TITLES,
        "stage_artifacts": STAGE_ARTIFACTS,
        "review": review,
        "contents": contents,
        "still_files": still_files,
        "running": _live_running(store, job_id),
        "topic": state.get("topic", ""),
        "statuses": state.get("stage_statuses", {}),
        "artifacts": state.get("artifacts", {}),
    })


@app.post("/jobs/{job_id}/redo")
def redo_stage(job_id: str, stage: str = Form(...), feedback: str = Form("")):
    store = _store()
    if not store.exists(job_id):
        raise HTTPException(404, "unknown job")
    if job_id in _running:
        raise HTTPException(409, "job is running; wait for it to pause")
    if stage not in STAGE_ORDER:
        raise HTTPException(400, f"unknown stage {stage}")
    _run_async(job_id, lambda: _runner().redo(job_id, stage, feedback.strip()))
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


@app.get("/jobs/{job_id}/status")
def job_status(job_id: str):
    store = _store()
    if not store.exists(job_id):
        raise HTTPException(404, "unknown job")
    _ensure_healed(job_id)
    state = store.load_state(job_id)
    reg_status = store.registry()["jobs"].get(job_id, {}).get("status")
    running = _live_running(store, job_id)
    return {"status": reg_status,
            "review": state.get("review"), "finished": bool(state.get("finished")),
            "running": running, "error": state.get("error"),
            "stage_statuses": state.get("stage_statuses", {}),
            "artifacts": {k: v.get("path") for k, v in (state.get("artifacts") or {}).items()}}


@app.get("/jobs/{job_id}/telemetry")
def job_telemetry(job_id: str):
    """Telemetry summary: stage timings, LLM calls, tokens, est. cost."""
    from . import telemetry as T
    store = _store()
    if not store.exists(job_id):
        raise HTTPException(404, "unknown job")
    s = _settings()
    events = T.read_events(store.dir(job_id))
    return {"summary": T.summarize(events, s.price_input_per_m, s.price_output_per_m),
            "events": len(events),
            "llm_calls": [e for e in events if e.get("kind") == "llm"][-50:]}


def _run_async(job_id: str, fn):
    """Run a graph mutation in a background thread; job page polls /status."""
    _running.add(job_id)

    def work():
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]web action failed:[/red] {exc}")
        finally:
            _running.discard(job_id)

    threading.Thread(target=work, daemon=True).start()


def _act(job_id: str, decision: dict):
    runner = _runner()
    if not _store().load_state(job_id).get("review"):
        runner.start(job_id)
    else:
        runner.act(job_id, decision)


@app.post("/jobs/{job_id}/action")
def action(job_id: str, action: str = Form(...), feedback: str = Form(""),
           edits: str = Form("")):
    store = _store()
    if not store.exists(job_id):
        raise HTTPException(404, "unknown job")
    if job_id in _running:
        raise HTTPException(409, "job is running; wait for it to pause")
    if action == "feedback" and not feedback.strip():
        raise HTTPException(400, "feedback text required")
    decisions = {"approve": {"action": "approve"}, "skip": {"action": "skip"},
                 "feedback": {"action": "feedback", "feedback": feedback.strip()},
                 "manual": {"action": "manual"}}
    if action == "revise":
        try:
            parsed = json.loads(edits)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"edits must be valid JSON: {exc}")
        if not isinstance(parsed, list) or not parsed:
            raise HTTPException(400, "edits must be a non-empty JSON list")
        clean = []
        for e in parsed:
            if not isinstance(e, dict) or "scene" not in e or "instruction" not in e:
                raise HTTPException(400, "each edit needs scene + instruction")
            mode = e.get("mode", "tweak_code")
            if mode not in ("tweak_code", "replace_concept"):
                raise HTTPException(400, f"unknown mode {mode!r}")
            clean.append({"scene": int(e["scene"]), "mode": mode,
                          "instruction": str(e["instruction"])})
        decisions["revise"] = {"action": "revise", "edits": clean}
    if action not in decisions:
        raise HTTPException(400, f"unknown action {action}")
    _run_async(job_id, lambda: _act(job_id, decisions[action]))
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


@app.post("/jobs/{job_id}/edit")
def edit_artifact(job_id: str, name: str = Form(...), content: str = Form("")):
    store = _store()
    state = store.load_state(job_id)
    entry = (state.get("artifacts") or {}).get(name)
    if not entry:
        raise HTTPException(404, f"unknown artifact {name}")
    path = Path(entry["path"])
    if path.suffix == ".json":
        try:
            json.loads(content)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"invalid JSON: {exc}")
    path.write_text(content, encoding="utf-8")
    return RedirectResponse(f"/jobs/{job_id}?saved={name}", status_code=303)


@app.get("/jobs/{job_id}/artifact/{name}")
def artifact(job_id: str, name: str):
    store = _store()
    state = store.load_state(job_id)
    entry = (state.get("artifacts") or {}).get(name)
    if not entry:
        raise HTTPException(404, f"unknown artifact {name}")
    return FileResponse(entry["path"])


@app.get("/jobs/{job_id}/still/{fname}")
def still_file(job_id: str, fname: str):
    if "/" in fname or "\\" in fname or not (fname.startswith("scene_")
                                             or fname.startswith("qa_")
                                             or fname.startswith("preview_")):
        raise HTTPException(400, "bad filename")
    p = _store().artifacts_dir(job_id) / "stills" / fname
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)

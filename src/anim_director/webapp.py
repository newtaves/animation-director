"""Review web app: dashboard + per-gate review pages over the same LangGraph state."""
import json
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


def _settings():
    """Allow tests to override settings via app.state.settings."""
    if getattr(app.state, "settings", None) is not None:
        return app.state.settings
    return get_settings()


def _store() -> JobStore:
    return JobStore(_settings())


def _runner() -> Runner:
    return Runner(_store(), _settings())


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
        "running": job_id in _running,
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
    state = store.load_state(job_id)
    return {"status": store.registry()["jobs"].get(job_id, {}).get("status"),
            "review": state.get("review"), "finished": bool(state.get("finished")),
            "running": job_id in _running, "error": state.get("error"),
            "artifacts": {k: v.get("path") for k, v in (state.get("artifacts") or {}).items()}}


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
def action(job_id: str, action: str = Form(...), feedback: str = Form("")):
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
    if "/" in fname or "\\" in fname or not fname.startswith("qa_"):
        raise HTTPException(400, "bad filename")
    p = _store().artifacts_dir(job_id) / "stills" / fname
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)

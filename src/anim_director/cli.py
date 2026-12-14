"""anim — CLI for the anim-director pipeline."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .config import PROJECT_DIR, Settings, get_settings
from .store import JobStore
from .utils import STAGE_ORDER, console

app = typer.Typer(help="anim-director: LLM + human-in-the-loop animated shorts.",
                  no_args_is_help=True, pretty_exceptions_show_locals=False)
jobs_app = typer.Typer(help="job inspection")
app.add_typer(jobs_app, name="jobs")


def _store() -> JobStore:
    return JobStore(get_settings())


@app.command()
def new(topic: str, tiny: bool = typer.Option(False, help="fast low-res pipeline"),
        auto: str = typer.Option(None, help="gates to auto-approve: all | none | comma list "
                                            "(default: research,voice,audio,render)")):
    """Create a job and run the pipeline until the first review gate."""
    from .runner import Runner
    store = _store()
    job_id = store.create(topic, tiny=tiny, auto=auto)
    console.print(f"[bold green]job created[/bold green] {job_id}")
    Runner(store, get_settings()).start(job_id)
    _print_status(store, job_id)


@app.command()
def resume(job_id: str):
    """Resume a job waiting at a review gate (interactive if not served by web)."""
    from .runner import Runner
    store = _store()
    Runner(store, get_settings()).resume_interactive(job_id)
    _print_status(store, job_id)


@app.command()
def approve(job_id: str):
    """Approve the pending stage (non-interactive)."""
    from .runner import Runner
    Runner(_store(), get_settings()).act(job_id, {"action": "approve"})
    console.print("[green]approved[/green]")


@app.command()
def feedback(job_id: str, text: str):
    """Send revision feedback for the pending stage (non-interactive)."""
    from .runner import Runner
    Runner(_store(), get_settings()).act(job_id, {"action": "feedback", "feedback": text})
    console.print("[green]revision requested[/green]")


@app.command()
def skip(job_id: str):
    """Skip the pending stage (uses defaults / continues without it)."""
    from .runner import Runner
    Runner(_store(), get_settings()).act(job_id, {"action": "skip"})
    console.print("[yellow]skipped[/yellow]")


@app.command()
def edit(job_id: str, artifact: str):
    """Open an artifact in $EDITOR; changes are picked up on the next resume."""
    store = _store()
    state = store.load_state(job_id)
    entry = (state.get("artifacts") or {}).get(artifact)
    if not entry:
        console.print(f"[red]unknown artifact {artifact!r}; have: {list((state.get('artifacts') or {}))}[/red]")
        raise typer.Exit(1)
    path = Path(entry["path"])
    editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or ("notepad" if sys.platform == "win32" else "vi")
    before = path.read_text(encoding="utf-8")
    subprocess.run([editor, str(path)], check=False)
    after = path.read_text(encoding="utf-8")
    if before != after:
        console.print(f"[green]edited[/green] {path} — run [bold]anim resume {job_id}[/bold] (or use the web app) to continue")
    else:
        console.print("no changes made")


@app.command()
def still(job_id: str, t: float):
    """Render one preview frame at time t (seconds) from the current scene spec."""
    from .engine.renderer import render_still
    store = _store()
    state = store.load_state(job_id)
    spec = state.get("scene_spec")
    if not spec:
        console.print("[red]no scene_spec yet — approve the storyboard stage first[/red]")
        raise typer.Exit(1)
    words = (state.get("timings") or {}).get("words", [])
    tiny = state.get("tiny", False)
    out = store.artifacts_dir(job_id) / "stills" / f"preview_{t:08.2f}.png"
    w, h, fps = get_settings().dims(tiny)
    render_still(spec, words, t, out, w, h)
    console.print(f"[green]wrote[/green] {out}")


@app.command()
def redo(job_id: str, stage: str = typer.Argument(None),
         feedback: str = typer.Option("", "--feedback", "-f", help="optional note for the LLM")):
    """Rewind to an earlier stage, re-run it, and re-open all later gates."""
    from .runner import Runner
    store = _store()
    state = store.load_state(job_id)
    if stage is None:
        statuses = state.get("stage_statuses", {})
        done = [s for s in STAGE_ORDER if statuses.get(s)]
        for i, s in enumerate(done, 1):
            console.print(f"  {i}. {s} ({statuses.get(s)})")
        idx = int(console.input("redo from which stage? [number] > ") or 0) - 1
        if idx < 0 or idx >= len(done):
            console.print("[red]no stage selected[/red]")
            raise typer.Exit(1)
        stage = done[idx]
    if not feedback:
        feedback = console.input("feedback for the LLM (enter to skip) > ").strip()
    Runner(_store(), get_settings()).redo(job_id, stage, feedback)
    console.print(f"[green]rewound to[/green] {stage}")
    _print_status(store, job_id)


@app.command()
def status(job_id: str = typer.Argument(None)):
    """Show job status (one job or all)."""
    store = _store()
    if job_id:
        _print_status(store, job_id)
        return
    table = Table(title="jobs")
    table.add_column("id"); table.add_column("topic"); table.add_column("status")
    table.add_column("stage"); table.add_column("tiny"); table.add_column("updated")
    for entry in store.list_jobs():
        table.add_row(entry["job_id"] if "job_id" in entry else "", str(entry.get("topic"))[:40],
                      entry.get("status", "?"), entry.get("stage") or "-",
                      "yes" if entry.get("tiny") else "", entry.get("updated", ""))
    console.print(table)


def _print_status(store: JobStore, job_id: str) -> None:
    if not store.exists(job_id):
        console.print(f"[red]unknown job {job_id}[/red]")
        raise typer.Exit(1)
    from .runner import Runner  # lazy: recover crashed runs on inspection
    Runner(store, get_settings()).ensure_recovered(job_id)
    state = store.load_state(job_id)
    table = Table(title=f"job {job_id}: {state.get('topic', '')[:50]}")
    table.add_column("stage"); table.add_column("status"); table.add_column("artifacts")
    statuses = state.get("stage_statuses", {})
    artifacts = state.get("artifacts", {})
    for stage in STAGE_ORDER:
        from .review import STAGE_ARTIFACTS
        arts = ", ".join(n for n, _k in STAGE_ARTIFACTS.get(stage, []) if n in artifacts)
        table.add_row(stage, statuses.get(stage, "-"), arts or "-")
    console.print(table)
    review = state.get("review")
    if review:
        console.print(f"[bold yellow]waiting for review:[/bold yellow] stage=[bold]{review['stage']}[/bold] "
                      f"-> [bold]anim resume {job_id}[/bold] or the web app")
    if state.get("finished"):
        console.print(f"[bold green]finished:[/bold green] {artifacts.get('final', {}).get('path', '')}")


@app.command()
def telemetry(job_id: str,
              calls: int = typer.Option(0, help="list the last N LLM calls"),
              tail: int = typer.Option(0, help="dump the last N raw events as JSON")):
    """Per-stage timings, LLM usage, tokens and estimated cost for a job."""
    from . import telemetry as T
    store = _store()
    if not store.exists(job_id):
        console.print(f"[red]unknown job {job_id}[/red]")
        raise typer.Exit(1)
    s = get_settings()
    events = T.read_events(store.dir(job_id))
    if not events:
        console.print("no telemetry recorded for this job yet")
        return
    summ = T.summarize(events, s.price_input_per_m, s.price_output_per_m)

    stage_table = Table(title="stage time", show_header=True)
    stage_table.add_column("stage")
    stage_table.add_column("seconds", justify="right")
    for stage, secs in summ["stage_seconds"].items():
        stage_table.add_row(stage, f"{secs:.1f}")
    console.print(stage_table)

    token_line = (f"tokens: in={summ['input_tokens'] or 0:,} out={summ['output_tokens'] or 0:,}"
                  f" total={summ['total_tokens'] or 0:,}")
    if summ["cost_est"] is not None:
        token_line += f"   est. cost: ${summ['cost_est']:.4f}"
    else:
        token_line += "   (set PRICE_INPUT_PER_M / PRICE_OUTPUT_PER_M for $ estimates)"
    console.print(f"[bold]LLM calls:[/bold] {summ['llm_calls']} "
                  f"({summ['llm_errors']} errored)   {token_line}")
    by_stage = ", ".join(f"{k}: {v}" for k, v in summ["llm_calls_by_stage"].items())
    if by_stage:
        console.print(f"[dim]calls by stage — {by_stage}[/dim]")
    console.print(f"[dim]raw captures: {store.dir(job_id) / 'llm_calls'}[/dim]")

    if calls:
        llm_events = [e for e in events if e.get("kind") == "llm"][-calls:]
        t = Table(title=f"last {len(llm_events)} LLM calls", show_header=True)
        for col in ("time", "stage", "schema", "att", "s", "in tok", "out tok", "capture"):
            t.add_column(col)
        for e in llm_events:
            t.add_row(e["ts"][11:19], e.get("stage", "?"), e.get("schema", "?"),
                      str(e.get("attempt", 0)), f"{e.get('duration_s', 0):.1f}",
                      str(e.get("input_tokens") or "-"), str(e.get("output_tokens") or "-"),
                      e.get("capture", ""))
        console.print(t)
    if tail:
        for e in events[-tail:]:
            console.print_json(json.dumps(e, ensure_ascii=False))


@app.command()
def web(host: str = typer.Option(None), port: int = typer.Option(None, min=1, max=65535)):
    """Start the review web app."""
    import uvicorn
    s = get_settings()
    from .webapp import app as webapp
    # timeout_graceful_shutdown is what makes Ctrl+C exit on Windows: open browser
    # connections (the <audio> range stream on mix.wav, status polls) would otherwise
    # keep the graceful drain waiting forever.
    uvicorn.run(webapp, host=host or s.web_host, port=port or s.web_port, log_level="info",
                timeout_keep_alive=5, timeout_graceful_shutdown=5)


@app.command()
def doctor():
    """Check the environment (ffmpeg, python deps, api key, network)."""
    s = get_settings()
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, note: str = ""):
        checks.append((name, ok, note))

    add("python 3.12", sys.version_info[:2] >= (3, 12), sys.version.split()[0])
    for binname in (s.ffmpeg, s.ffprobe):
        path = shutil.which(binname)
        add(binname, bool(path), path or "not on PATH")
    for modname in ("numpy", "scipy", "cairo", "PIL", "typer", "fastapi", "langgraph"):
        try:
            __import__(modname)
            add(f"import {modname}", True)
        except Exception as exc:  # noqa: BLE001
            add(f"import {modname}", False, str(exc)[:80])
    add("FIREWORKS_API_KEY set", bool(s.fireworks_api_key), "in anim-director/.env or env")
    add("FIREWORKS_MODEL set", bool(s.fireworks_model), s.fireworks_model)
    add("TAVILY_API_KEY set (web research)", bool(s.tavily_api_key),
        "in anim-director/.env or env (falls back to ddgs when unset)")
    add("EXA_API_KEY set (search backup)", bool(s.exa_api_key),
        "optional; used when Tavily fails")
    try:
        import rapidocr_onnxruntime  # noqa: F401
        add("import rapidocr (OCR QA)", True)
    except Exception as exc:  # noqa: BLE001
        add("import rapidocr (OCR QA)", False, str(exc)[:80])
    if s.fireworks_api_key:
        try:
            import httpx
            r = httpx.get("https://api.fireworks.ai/inference/v1/models",
                          headers={"Authorization": f"Bearer {s.fireworks_api_key}"}, timeout=20)
            add("fireworks api reachable", r.status_code == 200, f"HTTP {r.status_code}")
        except Exception as exc:  # noqa: BLE001
            add("fireworks api reachable", False, str(exc)[:80])
    add("jobs dir writable", os.access(s.jobs_dir.parent, os.W_OK), str(s.jobs_dir))
    add("project dir", PROJECT_DIR.exists(), str(PROJECT_DIR))

    table = Table(title="anim doctor")
    table.add_column("check"); table.add_column("ok"); table.add_column("note")
    fails = 0
    for name, ok, note in checks:
        table.add_row(name, "[green]OK[/green]" if ok else "[red]FAIL[/red]", note)
        fails += 0 if ok else 1
    console.print(table)
    raise typer.Exit(1 if fails else 0)


def main() -> None:
    app()


if __name__ == "__main__":
    main()

"""Runner: drives the graph per job, persists the state mirror, handles HITL decisions."""
import os
import subprocess
import time
from pathlib import Path

from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel

from .config import Settings
from .graph import build_graph, open_checkpointer
from .llm import LLMClient, fake_llm_map
from .nodes.stages import Deps
from .store import JobStore
from . import telemetry
from .utils import STAGE_ORDER, console

console = Console()


class Runner:
    def __init__(self, store: JobStore, settings: Settings, *,
                 fake_llm: bool | None = None, use_fake_tts: bool | None = None):
        self.store = store
        self.settings = settings
        self.use_fake_tts = bool(os.environ.get("ANIM_FAKE_TTS")) if use_fake_tts is None else use_fake_tts
        fake = fake_llm_map() if (fake_llm if fake_llm is not None
                                  else bool(os.environ.get("ANIM_FAKE_LLM"))) else None
        self.llm = LLMClient(settings, fake_map=fake)
        self.deps = Deps(settings, store, self.llm, use_fake_tts=self.use_fake_tts)

    # ---------- graph lifecycle ----------
    def _graph_for(self, job_id: str):
        cp = build_graph(self.deps, open_checkpointer(self.store.checkpoint_path(job_id)))
        return cp, {"configurable": {"thread_id": job_id}}

    def _pending_interrupt(self, graph, config):
        """Review payload from a pending interrupt in the checkpoint, if any."""
        try:
            snap = graph.get_state(config)
        except Exception:  # noqa: BLE001
            return None
        for t in snap.tasks or ():
            intr = getattr(t, "interrupts", None) or ()
            if intr:
                return intr[0].value
        return None

    def _run_graph(self, graph, inp, config):
        """Stream the run so the CLI shows stage progress instead of silence.
        Returns the interrupt payload when the graph parks at a review gate."""
        telemetry.bind_job(self.store.dir(config["configurable"]["thread_id"]))
        try:
            return self._stream(graph, inp, config)
        finally:
            telemetry.unbind_job()

    def _stream(self, graph, inp, config):
        interrupt_payload = None
        last = time.time()
        for chunk in graph.stream(inp, config, stream_mode="updates"):
            for name, upd in chunk.items():
                now = time.time()
                dt = now - last
                last = now
                if name == "__interrupt__":
                    try:
                        interrupt_payload = upd[0].value
                        console.print(f"[yellow]-> paused for review:[/yellow] "
                                      f"{interrupt_payload.get('stage')} "
                                      f"({interrupt_payload.get('title', '')})")
                        telemetry.log_event("gate", stage=interrupt_payload.get("stage"),
                                            title=interrupt_payload.get("title", ""))
                    except Exception:  # noqa: BLE001
                        console.print("[yellow]-> paused for review[/yellow]")
                elif name == "__end__":
                    continue
                else:
                    console.print(f"  [cyan]-> {name}[/cyan] ({dt:.1f}s)")
                    telemetry.log_event("stage", stage=name.replace("gate_", ""),
                                        gate=name.startswith("gate_"),
                                        duration_s=round(dt, 3))
        return interrupt_payload

    def _persist(self, job_id: str, config: dict, interrupt_payload: dict | None = None) -> dict:
        graph = self._graph_for(job_id)[0]
        values = graph.get_state(config).values
        payload = interrupt_payload
        if payload is None:
            # a crashed run can leave the interrupt committed in the checkpoint but
            # missing from the mirror — re-attach so the gate is reviewable again
            payload = self._pending_interrupt(graph, config)
        values["review"] = payload
        self.store.save_state(job_id, values)
        return values

    def _heal_review(self, job_id: str) -> bool:
        graph, config = self._graph_for(job_id)
        payload = self._pending_interrupt(graph, config)
        if not payload:
            return False
        values = graph.get_state(config).values
        values["review"] = payload
        self.store.save_state(job_id, values)
        return True

    # ---------- actions ----------
    def _log(self, job_id: str, kind: str, **fields):
        """Log one telemetry event for a job from outside a running graph."""
        try:
            telemetry.bind_job(self.store.dir(job_id))
            telemetry.log_event(kind, **fields)
        finally:
            telemetry.unbind_job()

    def start(self, job_id: str) -> dict:
        entry = next((e for e in self.store.list_jobs() if e.get("job_id") == job_id), {})
        self._log(job_id, "decision", action="start", topic=entry.get("topic", ""))
        graph, config = self._graph_for(job_id)
        init = {"job_id": job_id, "topic": entry.get("topic", ""), "tiny": entry.get("tiny", False),
                "style": {}, "stage_statuses": {}, "artifacts": {},
                "revisions": {}, "feedback": None, "manual_edit": False, "error": None,
                "finished": False, "auto_approve": entry.get("auto_approve"),
                "qa_rounds": 0, "target_scenes": [], "concept_scenes": [],
                "scene_directives": {}}
        try:
            with self.store.lock(job_id):
                self.store.register(job_id, status="running")
                interrupt_payload = self._run_graph(graph, init, config)
        except Exception as exc:  # noqa: BLE001
            self._fail(job_id, exc)
            raise
        return self._persist(job_id, config, interrupt_payload)

    def act(self, job_id: str, decision: dict) -> dict:
        if self.store.is_locked(job_id):
            raise RuntimeError(f"job {job_id} is running in another process — wait for it to pause. "
                               f"If you are sure it crashed, delete jobs/{job_id}/.lock and retry.")
        state = self.store.load_state(job_id)
        if not state.get("review"):
            # crashed run: the checkpoint may still hold the pending gate interrupt
            self._heal_review(job_id)
            state = self.store.load_state(job_id)
        if not state.get("review"):
            raise RuntimeError(f"job {job_id} is not waiting for review "
                               f"(status: {self.store.registry()['jobs'][job_id]['status']})")
        self._log(job_id, "decision", action=decision.get("action"),
                  stage=state["review"].get("stage"),
                  note=(decision.get("feedback") or "")[:200] or None)
        graph, config = self._graph_for(job_id)
        try:
            with self.store.lock(job_id):
                self.store.register(job_id, status="running")
                interrupt_payload = self._run_graph(graph, Command(resume=decision), config)
        except Exception as exc:  # noqa: BLE001
            self._fail(job_id, exc)
            raise
        return self._persist(job_id, config, interrupt_payload)

    def redo(self, job_id: str, target: str, feedback: str = "") -> dict:
        """Rewind to `target`: stages before it skip (artifacts kept, gates auto-approve),
        the target re-runs, and every later gate re-opens for review."""
        if target not in STAGE_ORDER:
            raise ValueError(f"unknown stage {target!r}; stages: {STAGE_ORDER}")
        self._log(job_id, "decision", action="redo", stage=target,
                  note=feedback[:200] or None)
        graph, config = self._graph_for(job_id)
        try:
            with self.store.lock(job_id):
                self.store.register(job_id, status="running")
                values = dict(graph.get_state(config).values)
                idx = STAGE_ORDER.index(target)
                values["redo_from"] = target
                values["feedback"] = feedback or ""
                if feedback:
                    values["last_feedback"] = {**(values.get("last_feedback") or {}), target: feedback}
                values["stage_statuses"] = {
                    **(values.get("stage_statuses") or {}),
                    **{s: "pending" for s in STAGE_ORDER[idx:]},
                }
                values.update({"review": None, "finished": False, "error": None,
                               "manual_edit": False, "last_decision": None,
                               "qa_rounds": 0, "target_scenes": [],
                               "concept_scenes": [], "scene_directives": {}})
                interrupt_payload = self._run_graph(graph, values, config)
        except Exception as exc:  # noqa: BLE001
            self._fail(job_id, exc)
            raise
        return self._persist(job_id, config, interrupt_payload)

    def ensure_recovered(self, job_id: str) -> None:
        """Public crash recovery: if the registry says 'running' but no live process
        holds the lock, re-attach a pending gate review from the checkpoint (fixing
        the registry) — or mark the job 'interrupted' if it died mid-stage."""
        reg = self.store.registry()["jobs"].get(job_id, {})
        if reg.get("status") != "running":
            return
        if self.store.is_locked(job_id):
            return  # a live CLI/web process owns it
        self._heal_review(job_id)
        if self.store.registry()["jobs"].get(job_id, {}).get("status") == "running":
            self.store.register(job_id, status="interrupted")

    def _fail(self, job_id: str, exc: Exception):
        console.print(f"[bold red]stage failed:[/bold red] {exc}")
        try:
            telemetry.bind_job(self.store.dir(job_id))
            telemetry.log_event("error", error=str(exc)[:600])
        finally:
            telemetry.unbind_job()
        self.store.register(job_id, status="failed", error=str(exc)[:500])

    # ---------- interactive CLI resume ----------
    def resume_interactive(self, job_id: str) -> None:
        while True:
            state = self.store.load_state(job_id)
            review = state.get("review")
            if not review:
                console.print("[green]nothing waiting for review.[/green]")
                return
            body = review.get("preview", "")
            if review.get("feedback_note"):
                body = f"[revision request]: {review['feedback_note']}\n\n{body}"
            console.print(Panel(body, title=f"{review['title']}  (rev {review.get('revision', 0)})",
                                border_style="yellow"))
            can_fb = review.get("can_feedback", True)
            choices = "a=approve, f=feedback, e=edit manually, s=skip, w=web, q=quit"
            if review.get("can_revise"):
                choices = "a=approve, r=revise scenes, f=feedback, e=edit manually, s=skip, w=web, q=quit"
            ans = console.input(f"[bold]{choices}[/bold] > ").strip().lower()
            if ans == "a":
                self.act(job_id, {"action": "approve"})
            elif ans == "r" and review.get("can_revise"):
                console.print("[dim]one edit per line: <scene#> <code|concept> <instruction>[/dim]")
                edits = []
                while True:
                    line = console.input("edit (blank = apply)> ").strip()
                    if not line:
                        break
                    parts = line.split(None, 2)
                    if len(parts) < 3 or not parts[0].isdigit():
                        console.print("[red]need: <scene#> <code|concept> <instruction>[/red]")
                        continue
                    edits.append({"scene": int(parts[0]),
                                  "mode": "replace_concept" if parts[1].lower().startswith("con")
                                  else "tweak_code",
                                  "instruction": parts[2]})
                if edits:
                    self.act(job_id, {"action": "revise", "edits": edits})
            elif ans == "f" and can_fb:
                fb = console.input("feedback> ").strip()
                if fb:
                    self.act(job_id, {"action": "feedback", "feedback": fb})
            elif ans == "e":
                art = review["artifacts"][0]["name"] if review.get("artifacts") else ""
                entry = (state.get("artifacts") or {}).get(art)
                if entry:
                    editor = os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "vi")
                    subprocess.run([editor, entry["path"]], check=False)
                    self.act(job_id, {"action": "manual"})
            elif ans == "s":
                self.act(job_id, {"action": "skip"})
            elif ans == "w":
                console.print(f"open http://{self.settings.web_host}:{self.settings.web_port}/jobs/{job_id}")
                return
            else:
                return
            new_state = self.store.load_state(job_id)
            if new_state.get("finished"):
                final = (new_state.get("artifacts") or {}).get("final", {})
                console.print(Panel(f"[bold green]job finished[/bold green]\n{final.get('path', '')}"))
                return

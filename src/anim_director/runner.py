"""Runner: drives the graph per job, persists the state mirror, handles HITL decisions."""
import os
from pathlib import Path

from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel

from .config import Settings
from .graph import build_graph, open_checkpointer
from .llm import LLMClient, fake_llm_map
from .nodes.stages import Deps
from .store import JobStore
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

    def _persist(self, job_id: str, config: dict, result: dict | None = None) -> dict:
        graph = self._graph_for(job_id)[0]
        values = graph.get_state(config).values
        payload = None
        if result and result.get("__interrupt__"):
            payload = result["__interrupt__"][0].value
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
    def start(self, job_id: str) -> dict:
        entry = next((e for e in self.store.list_jobs() if e.get("job_id") == job_id), {})
        graph, config = self._graph_for(job_id)
        init = {"job_id": job_id, "topic": entry.get("topic", ""), "tiny": entry.get("tiny", False),
                "style": {}, "stage_statuses": {}, "artifacts": {},
                "revisions": {}, "feedback": None, "manual_edit": False, "error": None,
                "finished": False}
        try:
            with self.store.lock(job_id):
                self.store.register(job_id, status="running")
                result = graph.invoke(init, config)
        except Exception as exc:  # noqa: BLE001
            self._fail(job_id, exc)
            raise
        return self._persist(job_id, config, result)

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
        graph, config = self._graph_for(job_id)
        try:
            with self.store.lock(job_id):
                self.store.register(job_id, status="running")
                result = graph.invoke(Command(resume=decision), config)
        except Exception as exc:  # noqa: BLE001
            self._fail(job_id, exc)
            raise
        return self._persist(job_id, config, result)

    def redo(self, job_id: str, target: str, feedback: str = "") -> dict:
        """Rewind to `target`: stages before it skip (artifacts kept, gates auto-approve),
        the target re-runs, and every later gate re-opens for review."""
        if target not in STAGE_ORDER:
            raise ValueError(f"unknown stage {target!r}; stages: {STAGE_ORDER}")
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
                               "manual_edit": False, "last_decision": None})
                result = graph.invoke(values, config)
        except Exception as exc:  # noqa: BLE001
            self._fail(job_id, exc)
            raise
        return self._persist(job_id, config, result)

    def _fail(self, job_id: str, exc: Exception):
        console.print(f"[bold red]stage failed:[/bold red] {exc}")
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
            ans = console.input(f"[bold]{choices}[/bold] > ").strip().lower()
            if ans == "a":
                self.act(job_id, {"action": "approve"})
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

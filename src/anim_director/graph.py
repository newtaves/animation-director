"""LangGraph assembly: stage nodes + human review gates (interrupt-based)."""
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from .nodes.stages import PRIMARY_ARTIFACT, Deps, make_nodes
from .review import build_payload
from .state import JobState
from .utils import STAGE_ORDER

# stages where a human "skip" makes sense (others fall back to approve)
SKIPPABLE = {"research", "qa"}


def make_gate(stage: str, skippable: bool, store, max_revisions: int):
    def gate(state: JobState) -> dict:
        # during a redo, gates before the target stage auto-approve so the
        # pipeline flows straight to the stage being redone
        rf = state.get("redo_from")
        if rf and STAGE_ORDER.index(stage) < STAGE_ORDER.index(rf):
            return {"stage_statuses": {stage: "approved"},
                    "last_decision": {"action": "approve"}, "review": None}
        payload = build_payload(stage, state, store, state["job_id"])
        payload["can_feedback"] = (state.get("revisions") or {}).get(stage, 0) < max_revisions
        decision = interrupt(payload)  # paused here until Command(resume=...)
        action = (decision or {}).get("action", "approve")
        out: dict = {"review": None, "last_decision": dict(decision or {}), "redo_from": None}
        if action == "feedback":
            out["feedback"] = (decision or {}).get("feedback", "")
            out["last_feedback"] = {stage: out["feedback"]}
            out["stage_statuses"] = {stage: "running"}
        elif action == "manual":
            name = PRIMARY_ARTIFACT[stage]
            if store.artifact_changed(state["job_id"], state, name):
                # human edited the file: send it back through the stage to re-derive state
                out["manual_edit"] = True
                out["last_decision"] = {"action": "manual_redo"}
                out["stage_statuses"] = {stage: "running"}
            else:
                out["stage_statuses"] = {stage: "approved"}
        elif action == "skip" and skippable:
            out["stage_statuses"] = {stage: "skipped"}
        else:
            out["stage_statuses"] = {stage: "approved"}
        if stage == "mux" and out["stage_statuses"].get(stage) == "approved":
            out["finished"] = True
        return out
    return gate


def build_graph(deps: Deps, checkpointer: SqliteSaver):
    nodes = make_nodes(deps)
    g = StateGraph(JobState)
    g.add_node("bootstrap", lambda state: {"job_id": state["job_id"], "topic": state["topic"],
                                           "tiny": state.get("tiny", False)})
    for stage in STAGE_ORDER:
        g.add_node(stage, nodes[stage])
        g.add_node(f"gate_{stage}", make_gate(stage, stage in SKIPPABLE, deps.store,
                                              deps.settings.max_revisions))
    g.set_entry_point("bootstrap")

    # wire linear chain with gates
    prev = "bootstrap"
    for i, stage in enumerate(STAGE_ORDER):
        if prev == "bootstrap":
            g.add_edge(prev, stage)  # first stage only; later gates route conditionally
        nxt = STAGE_ORDER[i + 1] if i + 1 < len(STAGE_ORDER) else None
        g.add_conditional_edges(
            stage, lambda s, st=stage: (
                "storyboard" if (st == "qa" and (s.get("qa_report") or {}).get("verdict") == "fix"
                                 and (s.get("revisions") or {}).get("storyboard", 0)
                                 < deps.settings.max_revisions) else f"gate_{st}"),
            {"storyboard": "storyboard", f"gate_{stage}": f"gate_{stage}"})
        if nxt:
            path_map = {nxt: nxt, stage: stage}
            g.add_conditional_edges(
                f"gate_{stage}",
                lambda s, n=nxt, st=stage: n if (s.get("last_decision") or {}).get("action")
                not in ("feedback", "manual_redo") else st,
                path_map)
        else:
            g.add_edge(f"gate_{stage}", END)
        prev = f"gate_{stage}"
    return g.compile(checkpointer=checkpointer)


def open_checkpointer(db_path):
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)

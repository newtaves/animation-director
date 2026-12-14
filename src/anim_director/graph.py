"""LangGraph assembly: stage nodes + human review gates (interrupt-based)."""
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from . import telemetry
from .nodes.stages import PRIMARY_ARTIFACT, Deps, make_nodes
from .review import build_payload
from .state import JobState
from .utils import STAGE_ORDER, console

# stages where a human "skip" makes sense (others fall back to approve)
SKIPPABLE = {"research", "qa"}

# hand-off stages that never get their own review gate: the human judges rendered
# stills at the QA gate, never code or the shot plan
NO_GATE = {"shot_list", "storyboard", "encode"}


def resolve_auto(state: JobState, settings) -> set[str]:
    """Stages whose gates auto-approve. The job's `auto_approve` (set by
    `anim new --auto`) wins over the ANIM_AUTO_APPROVE setting.
    Value forms: "all" | "none" | "" (unset) | comma-separated stage names."""
    raw = state.get("auto_approve")
    if raw is None:
        raw = settings.auto_approve
    raw = (raw or "").strip().lower()
    if raw == "all":
        return set(STAGE_ORDER)
    if raw in ("", "none"):
        return set()
    return {s.strip() for s in raw.split(",") if s.strip() in STAGE_ORDER}


def _qa_edits(decision: dict) -> tuple[list[int], list[int], dict[int, str]]:
    """Parse a per-scene revise payload: {edits: [{scene, mode, instruction}]}."""
    targets: set[int] = set()
    concept: set[int] = set()
    directives: dict[int, str] = {}
    for e in (decision or {}).get("edits") or []:
        try:
            idx = int(e.get("scene"))
        except (TypeError, ValueError):
            continue
        targets.add(idx)
        if e.get("mode") == "replace_concept":
            concept.add(idx)
        directives[idx] = str(e.get("instruction") or "").strip()
    return sorted(targets), sorted(concept), directives


def make_gate(stage: str, skippable: bool, store, max_revisions: int, settings):
    def gate(state: JobState) -> dict:
        # hand-off stages flow straight through, in every mode — but during a redo
        # a pass-through gate before the target must preserve `redo_from`
        if stage in NO_GATE:
            rf = state.get("redo_from")
            if rf and STAGE_ORDER.index(stage) < STAGE_ORDER.index(rf):
                return {"stage_statuses": {stage: "approved"},
                        "last_decision": {"action": "approve"}, "review": None}
            return {"stage_statuses": {stage: "approved"},
                    "last_decision": {"action": "auto"}, "review": None, "redo_from": None}
        # during a redo, gates before the target stage auto-approve so the
        # pipeline flows straight to the stage being redone
        rf = state.get("redo_from")
        if rf and STAGE_ORDER.index(stage) < STAGE_ORDER.index(rf):
            return {"stage_statuses": {stage: "approved"},
                    "last_decision": {"action": "approve"}, "review": None}
        # a QA revision loop must reach QA again without stopping at audio/render
        if state.get("target_scenes") and stage in ("audio", "render"):
            telemetry.log_event("decision", action="auto", stage=stage, note="qa revision loop")
            return {"stage_statuses": {stage: "approved"},
                    "last_decision": {"action": "auto"}, "review": None, "redo_from": None}
        # a stage that skipped itself (audio: inputs unchanged) needs no re-review
        if state.get("stage_statuses", {}).get(stage) == "reused":
            telemetry.log_event("decision", action="auto", stage=stage, note="inputs unchanged")
            return {"stage_statuses": {stage: "approved"},
                    "last_decision": {"action": "auto"}, "review": None, "redo_from": None}
        # configurable fatigue relief: low-stakes gates auto-approve unless flagged
        # (never during a redo — an explicit rewind re-opens every gate from the target)
        if not rf and stage in resolve_auto(state, settings):
            telemetry.log_event("decision", action="auto", stage=stage, note="auto_approve")
            return {"stage_statuses": {stage: "approved"},
                    "last_decision": {"action": "auto"}, "review": None, "redo_from": None,
                    "finished": stage == "mux"}
        payload = build_payload(stage, state, store, state["job_id"])
        payload["can_feedback"] = (state.get("revisions") or {}).get(stage, 0) < max_revisions
        payload["can_revise"] = stage == "qa"
        decision = interrupt(payload)  # paused here until Command(resume=...)
        action = (decision or {}).get("action", "approve")
        out: dict = {"review": None, "last_decision": dict(decision or {}), "redo_from": None,
                     "finished": stage == "mux" and action not in ("feedback", "manual_redo")}
        if stage == "qa" and action == "revise":
            targets, concept, directives = _qa_edits(decision)
            if not targets:
                out["stage_statuses"] = {stage: "approved"}
                return out
            out.update({"target_scenes": targets, "concept_scenes": concept,
                        "scene_directives": directives, "qa_rounds": 0,
                        "stage_statuses": {stage: "running"}})
            telemetry.log_event("decision", action="revise", stage=stage,
                                scenes=targets, concept=concept)
            return out
        if stage == "qa" and action == "feedback":
            fb = (decision or {}).get("feedback", "")
            n = len(((state.get("scene_spec") or {}).get("scenes")) or [])
            out.update({"target_scenes": list(range(n)), "concept_scenes": [],
                        "scene_directives": {i: fb for i in range(n)}, "qa_rounds": 0,
                        "last_feedback": {stage: fb},
                        "stage_statuses": {stage: "running"}})
            return out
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
        return out
    return gate


def _qa_next(state: JobState) -> str:
    """After QA: route to the owning stage while rounds remain, else the human gate."""
    report = state.get("qa_report") or {}
    if report.get("verdict") == "fix" and state.get("target_scenes"):
        return "shot_list" if state.get("concept_scenes") else "storyboard"
    return "gate_qa"


def _qa_gate_next(state: JobState) -> str:
    """After the QA gate: revise edits jump straight back to the owning stage."""
    action = (state.get("last_decision") or {}).get("action")
    if action in ("revise", "feedback"):
        return "shot_list" if state.get("concept_scenes") else "storyboard"
    if action == "manual_redo":
        return "qa"
    return "encode"


def build_graph(deps: Deps, checkpointer: SqliteSaver):
    nodes = make_nodes(deps)
    g = StateGraph(JobState)
    g.add_node("bootstrap", lambda state: {"job_id": state["job_id"], "topic": state["topic"],
                                           "tiny": state.get("tiny", False)})
    for stage in STAGE_ORDER:
        g.add_node(stage, nodes[stage])
        g.add_node(f"gate_{stage}", make_gate(stage, stage in SKIPPABLE, deps.store,
                                              deps.settings.max_revisions, deps.settings))
    g.set_entry_point("bootstrap")
    g.add_edge("bootstrap", STAGE_ORDER[0])

    # wire linear chain with gates
    for i, stage in enumerate(STAGE_ORDER):
        nxt = STAGE_ORDER[i + 1] if i + 1 < len(STAGE_ORDER) else None
        if stage == "qa":
            # vision critic routes failures to the owning stage; humans decide at gate_qa
            g.add_conditional_edges("qa", _qa_next,
                                    {"shot_list": "shot_list", "storyboard": "storyboard",
                                     "gate_qa": "gate_qa"})
        else:
            g.add_conditional_edges(stage, lambda s, st=stage: f"gate_{st}",
                                    {f"gate_{stage}": f"gate_{stage}"})
        if stage == "qa":
            g.add_conditional_edges("gate_qa", _qa_gate_next,
                                    {"shot_list": "shot_list", "storyboard": "storyboard",
                                     "qa": "qa", "encode": "encode"})
        elif nxt:
            path_map = {nxt: nxt, stage: stage}
            g.add_conditional_edges(
                f"gate_{stage}",
                lambda s, n=nxt, st=stage: n if (s.get("last_decision") or {}).get("action")
                not in ("feedback", "manual_redo") else st,
                path_map)
        else:
            g.add_edge(f"gate_{stage}", END)
    return g.compile(checkpointer=checkpointer)


def open_checkpointer(db_path):
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)

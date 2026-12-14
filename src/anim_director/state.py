"""Job state schema (LangGraph channels) and stage constants."""
from typing import Annotated, Any, TypedDict


def merge_dict(left: dict | None, right: dict | None) -> dict:
    """Shallow-merge dicts so nodes can return partial updates."""
    out = dict(left or {})
    out.update(right or {})
    return out


class JobState(TypedDict, total=False):
    job_id: str
    topic: str
    tiny: bool
    style: dict[str, Any]

    # stage -> pending | running | needs_review | approved | skipped | failed
    stage_statuses: Annotated[dict[str, str], merge_dict]
    # artifact name -> {"path": str, "sha256": str, "revision": int}
    artifacts: Annotated[dict[str, dict[str, Any]], merge_dict]
    # stage -> number of LLM revisions so far
    revisions: Annotated[dict[str, int], merge_dict]

    # set by Runner.redo(): stages before this skip themselves and their gates
    # auto-approve; the target stage re-runs fully
    redo_from: str | None

    # pending review shown to the human (set right before interrupt())
    review: dict[str, Any] | None

    # human decision injected via Command(resume=...)
    feedback: str | None
    manual_edit: bool
    last_decision: dict[str, Any] | None

    # stage payloads
    facts: dict[str, Any] | None
    script: dict[str, Any] | None
    timings: dict[str, Any] | None
    audio_spec: dict[str, Any] | None
    scene_spec: dict[str, Any] | None
    qa_report: dict[str, Any] | None
    # visual plan produced by the shot_list stage (consumed by storyboard)
    shot_plan: dict[str, Any] | None

    # ---- QA revision loop (vision critic diagnoses, owners rewrite) ----
    # completed auto-repair rounds for the current QA pass; capped by qa_max_rounds
    qa_rounds: int
    # scene indices that must be rewritten next (empty when nothing is targeted)
    target_scenes: list[int] | None
    # targets whose CONCEPT is wrong (shot_list must rewrite their brief first)
    concept_scenes: list[int] | None
    # scene index -> concrete instruction from the vision critic or the human
    scene_directives: Annotated[dict[int, str], merge_dict]

    # hash of the audio stage's inputs (sentences/cuts/whips/total): when unchanged,
    # the audio stage reuses the existing spec + mix instead of regenerating
    audio_inputs_sha: str | None

    # per-job auto-approve: "all" | "none" | comma-separated stages; None = settings
    auto_approve: str | None

    # stage -> last feedback string (kept for display after the node clears `feedback`)
    last_feedback: Annotated[dict[str, str], merge_dict]

    duration: float
    error: str | None
    finished: bool

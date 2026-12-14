"""Vision QA: one multimodal critique per rendered still. No OCR, no pixel heuristics.

The vision critic only diagnoses. It never writes or repairs code; the scene coder
(storyboard node) and the shot planner (shot_list node) own the fixes.
"""
import base64
from pathlib import Path


def vision_check_still(llm_client, still_path: Path, brief: str, sentence: str,
                       scene_index: int = 0) -> dict:
    """Review one rendered still against its shot brief and voiceover line.

    Returns {"pass": bool, "scope": "code"|"concept", "critique": str}.
    Raises on transport/parse failure so the caller can degrade safely.
    """
    from ..nodes.schemas import VisionCheck
    from ..prompts import VISION_QA_SYSTEM, vision_qa_user
    b64 = base64.b64encode(Path(still_path).read_bytes()).decode("ascii")
    out = llm_client.complete_vision_json(
        VISION_QA_SYSTEM, vision_qa_user(brief, sentence, scene_index), b64, VisionCheck)
    return {"pass": bool(out.ok), "scope": out.scope, "critique": out.critique or ""}

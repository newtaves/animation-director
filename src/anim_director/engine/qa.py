"""Deterministic QA on rendered stills: OCR text bounds + basic pixel sanity."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def _ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()  # model load is expensive; reuse across stills


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _is_caption(f: dict, captions: list[str]) -> bool:
    """True if an OCR detection is one of the rendered captions (not a graphic label)."""
    t = _norm(f["text"])
    if not t:
        return False
    for cap in captions:
        c = _norm(cap)
        if not c:
            continue
        if t == c or (len(t) >= 8 and (t in c or c in t)):
            return True
    return False


def ocr_image(path: Path) -> list[dict]:
    engine = _ocr()
    res, _ = engine(str(path))
    out = []
    for box, txt, conf in (res or []):
        xs = [pt[0] for pt in box]; ys = [pt[1] for pt in box]
        out.append({"text": txt, "conf": float(conf),
                    "x0": float(min(xs)), "x1": float(max(xs)),
                    "y0": float(min(ys)), "y1": float(max(ys))})
    return out


def pixel_stats(path: Path) -> dict:
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    return {"std": round(float(im.std()), 4), "mean": round(float(im.mean()), 4)}


def vision_check_still(llm_client, still_path: Path, sentence: str) -> dict:
    """Vision-model review of one rendered still against its sentence.
    Returns {"pass": bool, "critique": str}; raises on transport/parse failure so
    the caller can degrade gracefully."""
    import base64
    from ..nodes.schemas import VisionCheck
    from ..prompts import VISION_QA_SYSTEM, vision_qa_user
    b64 = base64.b64encode(Path(still_path).read_bytes()).decode("ascii")
    out = llm_client.complete_vision_json(VISION_QA_SYSTEM, vision_qa_user(sentence),
                                          b64, VisionCheck)
    return {"pass": bool(out.ok), "critique": out.critique or ""}


def check_stills(still_paths: list[Path], w: int, h: int, captions: list[str] | None = None) -> dict:
    """Safe-area and sanity checks scaled to the render size."""
    sx = w / 1080
    sy = h / 1920
    captions = captions or []
    # captions render centered around y=1350 (1080x1920 space) — flag graphics text
    # that lands inside that band, ignoring the captions themselves
    cap_top, cap_bot = 1260 * sy, 1440 * sy
    issues: list[dict] = []
    reports = []
    for p in still_paths:
        stats = pixel_stats(p)
        if stats["std"] < 0.02:
            issues.append({"still": p.name, "severity": "high", "note": "frame is nearly blank"})
        found = ocr_image(p)
        for f in found:
            if f["conf"] < 0.75 or _is_caption(f, captions):
                continue
            if f["y1"] > cap_top and f["y0"] < cap_bot:
                issues.append({"still": p.name, "severity": "medium",
                               "note": f"text '{f['text'][:24]}' overlaps caption band",
                               "bbox": [f["x0"], f["y0"], f["x1"], f["y1"]]})
            if f["x0"] < 24 * sx or f["x1"] > (1080 - 24) * sx:
                issues.append({"still": p.name, "severity": "medium",
                               "note": f"text '{f['text'][:24]}' touches horizontal edge",
                               "bbox": [f["x0"], f["y0"], f["x1"], f["y1"]]})
        reports.append({"still": p.name, "stats": stats, "text_count": len(found)})
    return {"ok": not issues, "issues": issues, "stills": reports}

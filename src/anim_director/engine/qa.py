"""Deterministic QA on rendered stills: OCR text bounds + basic pixel sanity."""
from pathlib import Path

import numpy as np
from PIL import Image


def _ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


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


def check_stills(still_paths: list[Path], w: int, h: int) -> dict:
    """Safe-area and sanity checks scaled to the render size."""
    sx = w / 1080
    issues: list[dict] = []
    reports = []
    for p in still_paths:
        stats = pixel_stats(p)
        if stats["std"] < 0.02:
            issues.append({"still": p.name, "severity": "high", "note": "frame is nearly blank"})
        found = ocr_image(p)
        for f in found:
            if f["y0"] > 1430 * sx and f["y1"] < 1480 * sx and f["conf"] > 0.9 and f["y0"] > h * 0.78:
                # captions live around y=1350 (scaled); anything text-like just under 1480 is a collision risk
                if f["y0"] > 1470 * sx:
                    issues.append({"still": p.name, "severity": "medium",
                                   "note": f"text '{f['text'][:24]}' below caption band",
                                   "bbox": [f["x0"], f["y0"], f["x1"], f["y1"]]})
            if f["x0"] < 24 * sx or f["x1"] > (1080 - 24) * sx:
                issues.append({"still": p.name, "severity": "medium",
                               "note": f"text '{f['text'][:24]}' touches horizontal edge",
                               "bbox": [f["x0"], f["y0"], f["x1"], f["y1"]]})
        reports.append({"still": p.name, "stats": stats, "text_count": len(found)})
    return {"ok": not issues, "issues": issues, "stills": reports}

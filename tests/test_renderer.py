"""Renderer: deterministic frames, non-blank output, tiny-resolution scaling."""
import hashlib
from pathlib import Path

from anim_director.engine.renderer import Renderer

SPEC = {
    "title": "t", "total": 4.0, "whips": [],
    "palette": {},
    "captions": True,
    "scenes": [
        {"type": "earth_globe", "start": 0.0, "end": 2.0, "params": {"subhead": "test line"}},
        {"type": "label_card", "start": 2.0, "end": 4.0, "params": {"title": "HELLO", "lines": ["a", "b"], "icon": "bolt"}},
    ],
}
WORDS = [{"w": "test", "s": 0.1, "e": 0.5}, {"w": "line", "s": 0.5, "e": 0.9}]


def test_still_nonblank(tmp_path):
    r = Renderer(SPEC, WORDS, 270, 480, 12)
    p = r.render_still(0.5, tmp_path / "a.png")
    import numpy as np
    from PIL import Image
    im = Image.open(p).convert("RGBA")
    arr = np.asarray(im, dtype=float)
    # the whole frame must be opaque (scene backgrounds cover the canvas)
    assert arr[:, :, 3].min() == 255, "transparent (unpainted) pixels found"
    lum = np.asarray(im.convert("L"), dtype=float)
    assert lum.std() > 8  # scene has structure, not a flat fill


def test_deterministic(tmp_path):
    h = []
    for i in range(2):
        r = Renderer(SPEC, WORDS, 270, 480, 12)
        p = r.render_still(1.0, tmp_path / f"{i}.png")
        h.append(hashlib.sha256(p.read_bytes()).hexdigest())
    assert h[0] == h[1], "same spec+time must render byte-identical frames"


def test_caption_rendered(tmp_path):
    r = Renderer(SPEC, WORDS, 270, 480, 12)
    p = r.render_still(0.3, tmp_path / "c.png")
    from anim_director.engine.qa import ocr_image
    texts = " ".join(f["text"] for f in ocr_image(p)).lower()
    assert "test" in texts or "line" in texts


def test_video_smoke(tmp_path, settings):
    r = Renderer(SPEC, WORDS, 270, 480, 12)
    out = r.render_video(tmp_path / "silent.mp4", settings.ffmpeg)
    assert out.exists() and out.stat().st_size > 5000


GENERIC_SPEC = {
    "title": "g", "total": 4.0, "whips": [], "palette": {}, "captions": True,
    "scenes": [
        {"type": "generic", "start": 0.0, "end": 2.0, "bg": "space",
         "elements": [
             {"type": "orb", "x": 540, "y": 700, "size": 420, "color": "accent", "motion": "pulse"},
             {"type": "rings", "x": 540, "y": 700, "size": 500, "color": "danger", "motion": "spin"},
             {"type": "stick_figure", "x": 220, "y": 1100, "size": 280, "color": "cool"},
         ],
         "header": "BLACK HOLE AHEAD", "subhead": "one second", "chip": "DO NOT TOUCH", "note": ""},
        {"type": "generic", "start": 2.0, "end": 4.0, "bg": "lab",
         "elements": [
             {"type": "cross_section", "x": 540, "y": 900, "size": 700, "color": "accent"},
             {"type": "column", "x": 540, "y": 900, "size": 500, "color": "cool", "motion": "flicker"},
             {"type": "chart", "x": 770, "y": 560, "size": 380, "color": "danger", "params": {"count": 5}},
             {"type": "particles", "x": 300, "y": 620, "size": 300, "color": "white", "params": {"count": 16}},
         ],
         "header": "UNDER THE SURFACE", "subhead": "", "chip": "DEEP", "note": "heat rises"},
    ],
}


def test_generic_scene_renders_full_canvas(tmp_path):
    r = Renderer(GENERIC_SPEC, [], 270, 480, 12)
    p = r.render_still(1.0, tmp_path / "g.png")
    import numpy as np
    from PIL import Image
    arr = np.asarray(Image.open(p).convert("RGBA"), dtype=float)
    assert arr[:, :, 3].min() == 255, "unpainted pixels in generic scene"


def test_generic_scene_text_slots_ocr(tmp_path):
    r = Renderer(GENERIC_SPEC, [], 270, 480, 12)
    p = r.render_still(1.0, tmp_path / "g.png")
    from anim_director.engine.qa import ocr_image
    texts = " ".join(f["text"] for f in ocr_image(p)).lower()
    assert "black hole" in texts

"""QA engine: OCR detection and issue flags on synthetic images."""
import numpy as np
from PIL import Image, ImageDraw

from anim_director.engine.qa import check_stills, ocr_image


def _image_with_text(tmp_path, name, text, xy, size=60, bg=(20, 20, 30)):
    im = Image.new("RGB", (270, 480), bg)
    d = ImageDraw.Draw(im)
    d.text(xy, text, fill=(255, 255, 255))
    p = tmp_path / name
    p.write_bytes(im.tobytes() and b"") if False else im.save(p)
    return p


def test_ocr_detects_text(tmp_path):
    from PIL import ImageFont
    p = tmp_path / "t.png"
    im = Image.new("RGB", (270, 480), (15, 15, 25))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except OSError:
        font = ImageFont.load_default()
    d.text((30, 200), "TEST WORD", fill=(255, 255, 255), font=font)
    im.save(p)
    res = ocr_image(p)
    assert any("test" in f["text"].lower() for f in res)


def test_blank_frame_flagged(tmp_path):
    p = tmp_path / "blank.png"
    Image.new("RGB", (270, 480), (10, 10, 10)).save(p)
    report = check_stills([p], 270, 480)
    assert not report["ok"]
    assert any("blank" in i["note"] for i in report["issues"])


def test_healthy_frame_passes(tmp_path):
    arr = np.zeros((480, 270, 3), dtype=np.uint8)
    arr[:, :] = (40, 80, 120)
    arr[100:200, 50:220] = (240, 210, 80)
    noise = np.random.default_rng(1).integers(0, 25, arr.shape, dtype=np.uint8)
    im = Image.fromarray(arr.astype(int) + noise if False else (arr + noise).clip(0, 255))
    p = tmp_path / "ok.png"
    im.save(p)
    report = check_stills([p], 270, 480)
    assert report["ok"], report["issues"]

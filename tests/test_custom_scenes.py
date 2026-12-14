"""Custom scene code sandbox: validation, dry-run verification, b_custom rendering."""
import pytest

cairo = pytest.importorskip("cairo")

from anim_director.engine.catalog import Scene, validate_scene_code
from anim_director.engine.renderer import Renderer, b_custom, compile_scene_fn, dry_run_scene

GOOD = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
        "    h.draw_bg(ctx, 'space')\n"
        "    r = h.lerp(100, 300, h.ease_in_out(p))\n"
        "    ctx.set_source_rgba(*h.C(pal['accent'])[:3], 0.9)\n"
        "    ctx.arc(540, 760, r, 0, 6.2832)\n"
        "    ctx.fill()\n")

DIV_ZERO = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
            "    x = 1 / (1 - p)\n"
            "    ctx.arc(540, 700, x, 0, 6.2832); ctx.fill()\n")

BAD_MATRIX = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
              "    ctx.scale(0, 0)\n")

CUSTOM_SPEC = {"title": "t", "total": 3.0, "captions": False, "whips": [],
               "palette": {}, "scenes": [
                   {"type": "custom", "start": 0.0, "end": 3.0, "bg": "space", "code": GOOD}]}


def test_validate_accepts_good_code():
    assert validate_scene_code(GOOD) == GOOD
    Scene.model_validate({"type": "custom", "start": 0.0, "end": 3.0, "bg": "space", "code": GOOD})


def test_validate_rejects_imports():
    for bad in ("import os\n" + GOOD, "from math import sin\n" + GOOD):
        with pytest.raises(ValueError, match="imports are not allowed"):
            validate_scene_code(bad)


def test_validate_rejects_banned_builtins():
    for name in ("open", "eval", "exec", "getattr", "__import__", "breakpoint"):
        code = GOOD + f"    {name}()\n"
        with pytest.raises(ValueError, match="not allowed in scene code"):
            validate_scene_code(code)


def test_validate_rejects_underscore_attributes():
    with pytest.raises(ValueError, match="not allowed"):
        validate_scene_code(GOOD + "    d = ctx.__dict__\n")


def test_validate_rejects_missing_or_wrong_draw():
    with pytest.raises(ValueError, match="must define"):
        validate_scene_code("x = 1\n")
    with pytest.raises(ValueError, match="exactly"):
        validate_scene_code("def draw(a, b):\n    pass\n")
    with pytest.raises(ValueError, match="does not parse"):
        validate_scene_code("def draw(:\n")


def test_validate_rejects_top_level_loops():
    with pytest.raises(ValueError, match="top level"):
        validate_scene_code("while True:\n    pass\n" + GOOD)


def test_dry_run_passes_good_code():
    sc = {"start": 0.0, "end": 3.0, "code": GOOD}
    dry_run_scene(sc, {})  # no exception


def test_dry_run_catches_runtime_errors():
    with pytest.raises(ZeroDivisionError):
        dry_run_scene({"start": 0.0, "end": 3.0, "code": DIV_ZERO}, {})
    with pytest.raises(cairo.Error):
        dry_run_scene({"start": 0.0, "end": 3.0, "code": BAD_MATRIX}, {})


def test_dry_run_ignores_non_custom_scenes():
    dry_run_scene({"start": 0.0, "end": 3.0}, {})  # no code -> no-op


def test_b_custom_renders_painted_frame():
    import numpy as np
    from anim_director.engine.renderer import clear
    r = Renderer(CUSTOM_SPEC, [], 270, 480, 30)
    clear(r.ctx)
    r.draw_frame(1.5)
    r.surf.flush()
    buf = np.frombuffer(r.surf.get_data(), np.uint8).reshape(r.h, r.stride)
    arr = buf[:, :r.w * 4]
    assert arr.std() > 5, "custom scene frame is blank"
    assert len(r._fn_cache) == 1, "draw() must compile once, not per frame"
    clear(r.ctx)
    r.draw_frame(2.9)
    assert len(r._fn_cache) == 1, "cache must persist across frames"


def test_b_custom_falls_back_on_runtime_error(tmp_path):
    import numpy as np
    spec = dict(CUSTOM_SPEC, scenes=[
        {"type": "custom", "start": 0.0, "end": 3.0, "bg": "space", "code": BAD_MATRIX}])
    r = Renderer(spec, [], 270, 480, 30)
    out = r.render_still(1.0, tmp_path / "fb.png")   # must not raise
    import numpy
    r.surf.flush()
    buf = numpy.frombuffer(r.surf.get_data(), np.uint8).reshape(r.h, r.stride)
    assert buf[:, :r.w * 4].std() > 5, "fallback to b_generic should still paint (space bg)"
    assert out.exists()


def test_compile_scene_fn_sandbox_holds():
    fn = compile_scene_fn(GOOD)
    assert callable(fn)
    # exec-level defense in depth: banned builtins are absent from the sandbox,
    # so even if code slips past static validation the call itself fails
    sneaky = compile_scene_fn("def draw(ctx, t, lt, dur, p, pal, h):\n    return __import__('os')\n")
    with pytest.raises(NameError):
        sneaky(None, 0, 0, 0, 0, {}, None)

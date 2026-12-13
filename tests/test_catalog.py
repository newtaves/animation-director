"""Scene catalog: validation + normalization rules."""
import pytest
from pydantic import ValidationError

from anim_director.engine.catalog import SceneSpec, merge_palette, normalize_spec


def _spec(**over):
    base = dict(title="t", total=10.0, scenes=[
        {"type": "earth_globe", "start": 0, "end": 4, "params": {}},
        {"type": "label_card", "start": 4, "end": 7, "params": {}},
        {"type": "finale_title", "start": 7, "end": 10, "params": {}},
    ], whips=[])
    base.update(over)
    return SceneSpec(**base)


def test_unknown_builder_rejected():
    with pytest.raises(ValidationError, match="unknown scene type"):
        _spec(scenes=[{"type": "nope", "start": 0, "end": 10, "params": {}}])


def test_extra_params_rejected():
    with pytest.raises(ValidationError):
        _spec(scenes=[{"type": "earth_globe", "start": 0, "end": 10, "params": {}, "bogus": 1}])


def test_bad_palette_rejected():
    with pytest.raises(ValidationError, match="hex color"):
        _spec(palette={"accent": "red"})


def test_normalize_closes_gaps_and_snaps_whips():
    spec = _spec(scenes=[
        {"type": "earth_globe", "start": 0, "end": 3.8, "params": {}},
        {"type": "label_card", "start": 4.2, "end": 6.5, "params": {}},
        {"type": "finale_title", "start": 6.5, "end": 9.0, "params": {}},
    ], whips=[4.05, 8.5])
    out = normalize_spec(spec)
    sc = out["scenes"]
    assert sc[0]["start"] == 0.0
    assert sc[0]["end"] == sc[1]["start"]        # gap closed
    assert sc[-1]["end"] == 10.0                  # tail extended to total
    assert out["whips"] == [4.2]                  # snapped to nearest cut, dropped if far


def test_overlap_rejected_at_schema_level():
    with pytest.raises(ValidationError, match="overlap"):
        _spec(scenes=[
            {"type": "earth_globe", "start": 0, "end": 6, "params": {}},
            {"type": "label_card", "start": 4, "end": 7, "params": {}},
            {"type": "finale_title", "start": 7, "end": 10, "params": {}},
        ])


def test_merge_palette_defaults():
    d = {"palette": {"accent": "#123456"}}
    merge_palette(d)
    assert d["palette"]["accent"] == "#123456" and "danger" in d["palette"]


# ---------------- generic scenes ----------------
def _generic_scene(**over):
    sc = {"type": "generic", "start": 0, "end": 10, "bg": "space",
          "elements": [{"type": "orb", "x": 540, "y": 700, "size": 400, "color": "accent",
                        "motion": "pulse"}],
          "header": "test header"}
    sc.update(over)
    return sc


def test_generic_scene_accepts_elements():
    out = normalize_spec(_spec(scenes=[_generic_scene()]))
    assert out["scenes"][0]["elements"][0]["type"] == "orb"


def test_generic_without_elements_rejected():
    with pytest.raises(ValidationError, match="at least one element"):
        SceneSpec(**_spec(scenes=[_generic_scene(elements=[])]))


def test_unknown_element_type_rejected():
    with pytest.raises(ValidationError, match="unknown element type"):
        SceneSpec(**_spec(scenes=[_generic_scene(
            elements=[{"type": "dragon", "x": 540, "y": 700}])]))


def test_unknown_motion_and_color_rejected():
    with pytest.raises(ValidationError, match="unknown motion"):
        SceneSpec(**_spec(scenes=[_generic_scene(
            elements=[{"type": "orb", "motion": "teleport"}])]))
    with pytest.raises(ValidationError, match="unknown color token"):
        SceneSpec(**_spec(scenes=[_generic_scene(
            elements=[{"type": "orb", "color": "magenta"}])]))


def test_element_bounds_enforced():
    with pytest.raises(ValidationError):
        SceneSpec(**_spec(scenes=[_generic_scene(
            elements=[{"type": "orb", "x": 5000}])]))




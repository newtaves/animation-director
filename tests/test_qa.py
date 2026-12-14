"""Vision QA engine: one multimodal critique per still, no OCR/pixel heuristics."""
from anim_director.engine.qa import vision_check_still
from anim_director.nodes.schemas import VisionCheck


class StubVision:
    def __init__(self, result: dict):
        self.result = result
        self.text = ""

    def complete_vision_json(self, system, text, image_b64, schema, max_retries=1):
        assert schema is VisionCheck
        self.text = text
        return schema.model_validate(self.result)


def _png(tmp_path, name="scene_00.png"):
    p = tmp_path / name
    p.write_bytes(b"\x89PNG fake bytes")
    return p


def test_vision_check_passes_scope_and_brief(tmp_path):
    stub = StubVision({"pass": False, "scope": "concept",
                       "critique": "show a wave hitting a lit skyline"})
    out = vision_check_still(stub, _png(tmp_path), "a plain globe spins",
                             "the tsunami arrives", scene_index=3)
    assert out == {"pass": False, "scope": "concept",
                   "critique": "show a wave hitting a lit skyline"}
    assert "Shot 4" in stub.text
    assert "a plain globe spins" in stub.text and "the tsunami arrives" in stub.text
    assert "def draw" not in stub.text, "the critic never receives code"


def test_vision_check_pass_defaults_to_code_scope(tmp_path):
    stub = StubVision({"pass": True, "critique": ""})
    out = vision_check_still(stub, _png(tmp_path), "city at dusk", "the city never stops")
    assert out["pass"] is True and out["scope"] == "code" and out["critique"] == ""

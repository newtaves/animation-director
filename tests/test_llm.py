"""LLM client: JSON extraction, validation retry loop, fake-map short-circuit."""
import pytest
from pydantic import BaseModel


class Tiny(BaseModel):
    value: int


def test_extract_json_variants():
    from anim_director.llm import _extract_json
    assert _extract_json('{"value": 1}') == {"value": 1}
    assert _extract_json('```json\n{"value": 2}\n```') == {"value": 2}
    assert _extract_json('blah blah {"value": 3} trailing') == {"value": 3}


class _Resp:
    def __init__(self, content):
        self.content = content


def test_complete_json_retries_then_succeeds(settings):
    from anim_director.llm import LLMClient

    class Flaky:
        def __init__(self):
            self.n = 0

        def invoke(self, messages):
            self.n += 1
            if self.n == 1:
                return _Resp("this is not json at all")
            return _Resp('{"value": 7}')

    client = LLMClient(settings)
    client._model = Flaky()
    out = client.complete_json("sys", "user", Tiny)
    assert out.value == 7 and len(client.calls) == 2


def test_complete_json_gives_up_after_retries(settings):
    from anim_director.llm import LLMClient

    class AlwaysBad:
        def invoke(self, messages):
            return _Resp("nope")

    client = LLMClient(settings)
    client._model = AlwaysBad()
    with pytest.raises(RuntimeError, match="Tiny"):
        client.complete_json("sys", "user", Tiny, max_retries=1)


def test_fake_map_short_circuits(settings):
    from anim_director.llm import LLMClient, fake_llm_map
    from anim_director.nodes.schemas import FactsSpec

    client = LLMClient(settings, fake_map=fake_llm_map())
    out = client.complete_json("sys", "user anything", FactsSpec)
    assert out.claims and out.verified is True


def test_fake_vision_call_records_telemetry(settings, tmp_path):
    """Regression: the fake vision path once called record_llm without the `error`
    arg, which made every fake-mode vision QA fail and fall back to deterministic
    only. The vision path must record telemetry cleanly."""
    from anim_director import telemetry as T
    from anim_director.llm import LLMClient, fake_llm_map
    from anim_director.nodes.schemas import VisionCheck

    T.bind_job(tmp_path)
    try:
        client = LLMClient(settings, fake_map=fake_llm_map())
        out = client.complete_vision_json("sys", "a sentence", "b64img", VisionCheck)
        assert out.ok is True and out.critique == ""
        events = T.read_events(tmp_path)
        assert any(e["kind"] == "llm" and e["schema"] == "VisionCheck"
                   and e["stage"] == "qa" and e["ok"] for e in events)
    finally:
        T.unbind_job()


def test_real_fireworks_ping(settings):
    """Integration: a real (cheap) call to Fireworks. Skipped without an API key."""
    if not settings.fireworks_api_key:
        pytest.skip("no FIREWORKS_API_KEY")
    import httpx
    r = httpx.get("https://api.fireworks.ai/inference/v1/models",
                  headers={"Authorization": f"Bearer {settings.fireworks_api_key}"}, timeout=20)
    assert r.status_code == 200

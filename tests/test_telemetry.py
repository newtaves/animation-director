"""Telemetry: stage/gate/decision events, LLM call captures, token + cost summary."""
import json

from anim_director import telemetry as T
from anim_director.nodes.stages import make_storyboard


def test_record_llm_writes_event_and_capture(tmp_path):
    T.bind_job(tmp_path)
    try:
        prompt = "SYSTEM\nUSER payload"
        raw = '{"a": 1}'
        T.record_llm("SceneSpec", 0, 1.234, prompt, raw, {"a": 1}, None,
                     model="test-model", usage={"input_tokens": 100, "output_tokens": 40,
                                                "total_tokens": 140})
        events = T.read_events(tmp_path)
        assert len(events) == 1
        e = events[0]
        assert e["kind"] == "llm" and e["schema"] == "SceneSpec" and e["stage"] == "storyboard"
        assert e["input_tokens"] == 100 and e["ok"] is True
        assert e["prompt_chars"] == len(prompt) and e["raw_chars"] == len(raw)
        cap = tmp_path / "llm_calls" / e["capture"].split("/")[-1]
        assert cap.exists()
        full = json.loads(cap.read_text(encoding="utf-8"))
        assert full["raw"] == raw and full["prompt"] == prompt and full["parsed"] == {"a": 1}
    finally:
        T.unbind_job()


def test_failed_llm_call_is_recorded_with_error(tmp_path):
    T.bind_job(tmp_path)
    try:
        T.record_llm("FactsSpec", 1, 0.5, "p", "bad json", None, "ValidationError: x",
                     model="m", usage=None)
        e = T.read_events(tmp_path)[0]
        assert e["ok"] is False and e["error"] and e["stage"] == "research"
        assert e["attempt"] == 1
    finally:
        T.unbind_job()


def test_summarize_stage_time_tokens_and_cost():
    events = [
        {"kind": "stage", "stage": "research", "duration_s": 4.0},
        {"kind": "stage", "stage": "research", "duration_s": 1.5},
        {"kind": "stage", "stage": "script", "duration_s": 10.0},
        {"kind": "llm", "stage": "research", "input_tokens": 1_000_000, "output_tokens": 0},
        {"kind": "llm", "stage": "script", "input_tokens": 0, "output_tokens": 1_000_000},
    ]
    s = T.summarize(events, price_in=0.20, price_out=0.80)
    assert s["stage_seconds"] == {"research": 5.5, "script": 10.0}
    assert s["llm_calls"] == 2 and s["input_tokens"] == 1_000_000
    assert s["output_tokens"] == 1_000_000
    assert s["cost_est"] == round(0.20 + 0.80, 4)
    assert s["prices_per_m"] == {"input": 0.20, "output": 0.80}
    no_price = T.summarize(events)
    assert no_price["cost_est"] is None and no_price["total_tokens"] == 2_000_000


def test_unbound_logging_is_a_no_op():
    T.unbind_job()
    T.log_event("stage", stage="x", duration_s=1.0)  # must not raise
    T.record_llm("FactsSpec", 0, 0.1, "p", "r", {}, None, model="m")


def test_runner_run_records_stage_gate_and_llm_events(runner, store):
    job_id = store.create("telemetry e2e", tiny=True)
    runner.start(job_id)  # runs research (fake LLM) and parks at the research gate
    events = T.read_events(store.dir(job_id))
    kinds = [e["kind"] for e in events]
    assert "decision" in kinds and "stage" in kinds and "gate" in kinds and "llm" in kinds
    llm_events = [e for e in events if e["kind"] == "llm"]
    assert llm_events[0]["stage"] == "research" and llm_events[0]["model"] == "fake"
    # every stage event from the run is present, incl. the gate pass-through
    stages = [e["stage"] for e in events if e["kind"] == "stage"]
    assert "research" in stages
    # raw capture file exists even for fake calls
    assert any((store.dir(job_id) / "llm_calls").glob("*.json"))
    runner.act(job_id, {"action": "approve"})
    decisions = [e for e in T.read_events(store.dir(job_id)) if e["kind"] == "decision"]
    assert any(d.get("action") == "approve" for d in decisions)
    assert any(d.get("action") == "auto" for d in decisions), \
        "default auto-approved gates record their decision too"


def test_storyboard_dry_run_repairs_are_logged(tmp_path):
    from anim_director.config import Settings
    settings = Settings(jobs_dir=tmp_path / "jobs")
    from anim_director.store import JobStore
    store = JobStore(settings)
    job = store.create("sb tel", tiny=True)

    broken = "def draw(ctx, t, lt, dur, p, pal, h):\n    ctx.scale(0, 0)\n"
    good = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
            "    h.draw_bg(ctx, 'space')\n"
            "    ctx.arc(540, 700, 100 + 200 * p, 0, 6.2832)\n"
            "    ctx.fill()\n")
    plan = {"title": "t", "scenes": [
        {"start": 0.0, "end": 2.9, "bg": "space", "brief": "orb"},
        {"start": 2.9, "end": 5.8, "bg": "night", "brief": "city"}],
        "whips": [], "palette": {}}

    class Plan:
        def complete_json(self, system, user, schema, **kw):
            from anim_director.nodes.schemas import ScenePlan
            return schema.model_validate(ScenePlan.model_validate(plan).model_dump())

    class Code:
        def __init__(self):
            self.shot0 = 0

        def complete_json(self, system, user, schema, **kw):
            if '"shot_index": 0' in user:
                self.shot0 += 1
                return schema.model_validate({"code": broken if self.shot0 == 1 else good})
            return schema.model_validate({"code": good})

    from anim_director.nodes.stages import Deps as D
    from anim_director.nodes.stages import make_shot_list, make_storyboard
    state = {"job_id": job, "topic": "tel", "timings": {"sentences": [
        {"t0": 0.0, "t1": 2.9, "text": "a"}, {"t0": 2.9, "t1": 5.8, "text": "b"}]},
        "duration": 6.0, "artifacts": {}, "revisions": {}, "manual_edit": False}
    T.bind_job(store.dir(job))
    try:
        state.update(make_shot_list(D(settings=settings, store=store, llm=Plan()))(state))
        out = make_storyboard(D(settings=settings, store=store, llm=Code()))(state)
    finally:
        T.unbind_job()
    events = T.read_events(store.dir(job))
    info = [e for e in events if e.get("kind") == "info" and e.get("stage") == "storyboard"]
    assert info and info[0]["code_repairs"] == 1 and info[0]["fallbacks"] == 0
    assert info[0]["scenes"] == 2
    assert out["scene_spec"]["scenes"][0]["code"].startswith("def draw")

"""End-to-end graph test: fake LLM + fake TTS, tiny render, every gate, finish."""
from pathlib import Path


def test_full_pipeline_tiny(runner, store):
    job_id = store.create("e2e tiny", tiny=True)
    runner.start(job_id)
    for _ in range(16):
        state = store.load_state(job_id)
        if state.get("finished"):
            break
        review = state.get("review")
        assert review, f"stalled without review: {state.get('stage_statuses')}"
        runner.act(job_id, {"action": "approve"})
    state = store.load_state(job_id)
    assert state["finished"] is True
    final = Path(state["artifacts"]["final"]["path"])
    assert final.exists() and final.stat().st_size > 10_000
    # every stage approved in order, all artifacts recorded
    for stage in ("research", "script", "voice", "storyboard", "audio", "render", "qa", "mux"):
        assert state["stage_statuses"][stage] == "approved"
    for art in ("facts", "script", "vo", "words", "scene_spec", "audio_spec", "mix", "stills", "silent", "final"):
        assert art in state["artifacts"]


def test_resume_survives_process_restart(runner, store, settings):
    """Start in one Runner (simulating one CLI process), act with a new Runner."""
    job_id = store.create("restart", tiny=True)
    runner.start(job_id)
    assert store.load_state(job_id)["review"]["stage"] == "research"
    from anim_director.runner import Runner as R2
    fresh = R2(store, settings, fake_llm=True, use_fake_tts=True)
    fresh.act(job_id, {"action": "approve"})
    assert store.load_state(job_id)["review"]["stage"] == "script"


def test_redo_from_earlier_stage(runner, store, settings):
    """Park at the script gate, rewind to research with feedback, verify re-run + gates."""
    job_id = store.create("redo test", tiny=True)
    runner.start(job_id)
    runner.act(job_id, {"action": "approve"})          # parked at script gate
    assert store.load_state(job_id)["review"]["stage"] == "script"

    runner.redo(job_id, "research", feedback="redo research please")
    state = store.load_state(job_id)
    assert state["review"]["stage"] == "research"
    assert state["artifacts"]["facts"]["revision"] == 2
    assert state["stage_statuses"]["script"] == "pending"   # downstream invalidated
    assert state["review"]["feedback_note"] == "redo research please"

    # and the whole chain still completes after the rewind
    for _ in range(16):
        state = store.load_state(job_id)
        if state.get("finished"):
            break
        runner.act(job_id, {"action": "approve"})
    assert store.load_state(job_id)["finished"] is True


def test_redo_on_finished_job(runner, store):
    """Rewind mux on a finished job -> final.mp4 gets a new revision."""
    job_id = store.create("redo finished", tiny=True)
    runner.start(job_id)
    for _ in range(16):
        if store.load_state(job_id).get("finished"):
            break
        runner.act(job_id, {"action": "approve"})
    rev1 = store.load_state(job_id)["artifacts"]["final"]["revision"]
    runner.redo(job_id, "mux")
    state = store.load_state(job_id)
    assert state["review"]["stage"] == "mux"
    runner.act(job_id, {"action": "approve"})
    state = store.load_state(job_id)
    assert state["finished"] is True
    assert state["artifacts"]["final"]["revision"] == rev1 + 1


def test_redo_replaces_pending_review(runner, store):
    """Redo target earlier than the current pending gate supersedes that interrupt."""
    job_id = store.create("redo pending", tiny=True)
    runner.start(job_id)
    runner.act(job_id, {"action": "approve"})           # parked at script gate
    runner.redo(job_id, "script")                       # rewind to script itself
    state = store.load_state(job_id)
    assert state["review"]["stage"] == "script"
    assert state["artifacts"]["script"]["revision"] == 2
    runner.act(job_id, {"action": "approve"})           # thread still usable
    assert store.load_state(job_id)["review"]["stage"] == "voice"


def test_act_heals_lost_review_after_crash(runner, store):
    """A run that dies between gate-interrupt and state-save leaves the mirror
    without `review`; act() must recover it from the checkpoint and proceed."""
    job_id = store.create("crash heal", tiny=True)
    runner.start(job_id)
    state = store.load_state(job_id)
    state["review"] = None
    store.save_state(job_id, state)
    assert not store.load_state(job_id).get("review")
    runner.act(job_id, {"action": "approve"})
    assert store.load_state(job_id)["review"]["stage"] == "script"

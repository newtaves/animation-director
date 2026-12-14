"""End-to-end graph test: fake LLM + fake TTS, tiny render, every gate, finish."""
import json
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
    for stage in ("research", "script", "voice", "shot_list", "storyboard", "audio",
                  "render", "qa", "encode", "mux"):
        assert state["stage_statuses"][stage] == "approved", stage
    for art in ("facts", "script", "vo", "words", "shot_plan", "scene_spec",
                "audio_spec", "mix", "stills", "silent", "mux_check", "final"):
        assert art in state["artifacts"], art
    # the A/V gate measured the deliverable before the final review
    check = json.loads(Path(state["artifacts"]["mux_check"]["path"]).read_text())
    assert check["ok"] and abs(check["delta_s"]) <= 0.15 and check["lufs"] is not None


def test_resume_survives_process_restart(runner, store, settings):
    """Start in one Runner (simulating one CLI process), act with a new Runner."""
    job_id = store.create("restart", tiny=True, auto="none")
    runner.start(job_id)
    assert store.load_state(job_id)["review"]["stage"] == "research"
    from anim_director.runner import Runner as R2
    fresh = R2(store, settings, fake_llm=True, use_fake_tts=True)
    fresh.act(job_id, {"action": "approve"})
    assert store.load_state(job_id)["review"]["stage"] == "script"


def test_redo_from_earlier_stage(runner, store, settings):
    """Park at the script gate, rewind to research with feedback, verify re-run + gates."""
    job_id = store.create("redo test", tiny=True, auto="none")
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
    job_id = store.create("redo pending", tiny=True, auto="none")
    runner.start(job_id)
    runner.act(job_id, {"action": "approve"})           # parked at script gate
    runner.redo(job_id, "script")                       # rewind to script itself
    state = store.load_state(job_id)
    assert state["review"]["stage"] == "script"
    assert state["artifacts"]["script"]["revision"] == 2
    runner.act(job_id, {"action": "approve"})           # thread still usable
    assert store.load_state(job_id)["review"]["stage"] == "voice"


def test_audio_reused_on_visual_only_redo(runner, store):
    """Rewinding to the storyboard with unchanged cuts/whips must reuse the audio
    spec + mix (no regeneration, no revision bump) instead of paying for a new one."""
    job_id = store.create("audio reuse", tiny=True)
    runner.start(job_id)
    for _ in range(20):
        if store.load_state(job_id).get("finished"):
            break
        runner.act(job_id, {"action": "approve"})
    state = store.load_state(job_id)
    mix_rev = state["artifacts"]["mix"]["revision"]

    runner.redo(job_id, "storyboard")
    state = store.load_state(job_id)
    assert state["review"]["stage"] == "qa", "storyboard has no gate; audio reuses, QA pauses"
    runner.act(job_id, {"action": "approve"})       # -> encode -> parks at mux gate
    state = store.load_state(job_id)
    assert state["review"]["stage"] == "mux"
    assert state["artifacts"]["mix"]["revision"] == mix_rev, "mix not regenerated"
    assert state["stage_statuses"]["audio"] == "approved"

    # an explicit audio redo still regenerates and re-opens the audio gate
    mix_rev1 = state["artifacts"]["mix"]["revision"]
    runner.redo(job_id, "audio")
    state = store.load_state(job_id)
    assert state["review"]["stage"] == "audio"
    assert state["artifacts"]["mix"]["revision"] == mix_rev1 + 1, "explicit audio redo regenerates"


def test_auto_all_runs_unattended(runner, store):
    """--auto all: no gate ever pauses; the job finishes in one start() call."""
    job_id = store.create("auto all", tiny=True, auto="all")
    runner.start(job_id)
    state = store.load_state(job_id)
    assert state["finished"] is True and state.get("review") is None


def test_auto_none_keeps_every_gate(runner, store):
    """--auto none: strict mode, first pause is the research gate."""
    job_id = store.create("auto none", tiny=True, auto="none")
    runner.start(job_id)
    assert store.load_state(job_id)["review"]["stage"] == "research"


def test_act_heals_lost_review_after_crash(runner, store):
    """A run that dies between gate-interrupt and state-save leaves the mirror
    without `review`; act() must recover it from the checkpoint and proceed."""
    job_id = store.create("crash heal", tiny=True, auto="none")
    runner.start(job_id)
    state = store.load_state(job_id)
    state["review"] = None
    store.save_state(job_id, state)
    assert not store.load_state(job_id).get("review")
    runner.act(job_id, {"action": "approve"})
    assert store.load_state(job_id)["review"]["stage"] == "script"

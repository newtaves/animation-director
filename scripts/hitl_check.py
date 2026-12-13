"""Exercise every HITL flow on a fake tiny job: feedback loop, manual edit, skip, finish."""
import json
import os
import sys
from pathlib import Path

os.environ["ANIM_FAKE_LLM"] = "1"
os.environ["ANIM_FAKE_TTS"] = "1"
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from anim_director.cli import get_settings  # noqa: E402
from anim_director.runner import Runner  # noqa: E402
from anim_director.store import JobStore  # noqa: E402

store = JobStore(get_settings())
job_id = store.create("hitl flow test", tiny=True)
runner = Runner(store, get_settings())
runner.start(job_id)
ok = []


def review_stage() -> str:
    return (store.load_state(job_id).get("review") or {}).get("stage", "")


# 1. feedback loop at research
assert review_stage() == "research"
runner.act(job_id, {"action": "feedback", "feedback": "add a claim about glass"})
st = store.load_state(job_id)
assert review_stage() == "research" and st["artifacts"]["facts"]["revision"] == 2, st["artifacts"]
ok.append("feedback loop regenerates + bumps revision")

# 2. manual edit at research: change the file on disk, then act manual
facts_path = Path(st["artifacts"]["facts"]["path"])
data = json.loads(facts_path.read_text(encoding="utf-8"))
data["claims"].append({"fact": "Manual edit marker.", "source": "human"})
facts_path.write_text(json.dumps(data, indent=1), encoding="utf-8")
runner.act(job_id, {"action": "manual"})
st = store.load_state(job_id)
assert st.get("manual_edit") is False and st["artifacts"]["facts"]["revision"] == 3
assert any("Manual edit marker." in c["fact"] for c in st["facts"]["claims"])
runner.act(job_id, {"action": "approve"})
ok.append("manual edit reloads from disk and survives")

# 3. approve script, skip-voice is not allowed -> approve
assert review_stage() == "script"
runner.act(job_id, {"action": "approve"})
assert review_stage() == "voice"
runner.act(job_id, {"action": "skip"})  # voice not skippable -> treated as approve -> advances
assert store.load_state(job_id)["stage_statuses"]["voice"] == "approved"
assert review_stage() == "storyboard"
ok.append("voice skip falls back to approve (not skippable)")

# 4. manual edit storyboard spec: change a label, confirm renderer picks it up
assert review_stage() == "storyboard"
st = store.load_state(job_id)
spec_path = Path(st["artifacts"]["scene_spec"]["path"])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
spec["scenes"][0]["params"]["subhead"] = "HUMAN EDITED LABEL"
spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
runner.act(job_id, {"action": "manual"})   # -> manual_redo: node reloads from disk
st = store.load_state(job_id)
assert st["scene_spec"]["scenes"][0]["params"]["subhead"] == "HUMAN EDITED LABEL"
runner.act(job_id, {"action": "approve"})
ok.append("storyboard manual edit reloads without LLM")

# 5. approve audio + render + qa + mux -> finished
for stage in ("audio", "render", "qa", "mux"):
    assert review_stage() == stage, f"expected {stage}, at {review_stage()}"
    runner.act(job_id, {"action": "approve"})
final_state = store.load_state(job_id)
assert final_state.get("finished") is True
final = Path(final_state["artifacts"]["final"]["path"])
assert final.exists() and final.stat().st_size > 10_000
ok.append(f"full approval chain finishes -> {final.name}")

print("HITL FLOWS PASS:")
for o in ok:
    print(" [OK]", o)
print("job:", job_id)

"""Drive a tiny fake-LLM/fake-TTS job end-to-end (used by tests and manual smoke runs)."""
import os
import sys

os.environ.setdefault("ANIM_FAKE_LLM", "1")
os.environ.setdefault("ANIM_FAKE_TTS", "1")

from anim_director.cli import get_settings  # noqa: E402
from anim_director.runner import Runner  # noqa: E402
from anim_director.store import JobStore  # noqa: E402


def run(topic: str = "what if all lightning struck one spot") -> str:
    store = JobStore(get_settings())
    job_id = store.create(topic, tiny=True)
    runner = Runner(store, get_settings())
    runner.start(job_id)
    for _ in range(16):
        state = store.load_state(job_id)
        if state.get("finished"):
            print(f"FINISHED {job_id}: {state['artifacts']['final']['path']}")
            return job_id
        review = state.get("review")
        if not review:
            raise SystemExit(f"job stalled without review: {state.get('stage_statuses')}")
        action = {"action": "approve"}
        runner.act(job_id, action)
    raise SystemExit("too many gate cycles")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "what if all lightning struck one spot")

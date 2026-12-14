import os, sys
os.environ["ANIM_FAKE_LLM"] = "1"
os.environ["ANIM_FAKE_TTS"] = "1"
sys.path.insert(0, "src")
from fastapi.testclient import TestClient
from anim_director.webapp import app
from anim_director.store import JobStore
from anim_director.runner import Runner
from anim_director.cli import get_settings

app.state.settings = get_settings()
store = JobStore(get_settings())
runner = Runner(store, get_settings(), fake_llm=True, use_fake_tts=True)
job_id = store.create("poll test", tiny=True)
runner.start(job_id)
c = TestClient(app)
page = c.get(f"/jobs/{job_id}").text
assert "setTimeout(() => location.reload(), 2000)" not in page, "old unconditional reload still present"
assert "setInterval" in page and "/status" in page
assert "refreshbar" in page and "dirty = true" in page
j = c.get(f"/jobs/{job_id}/status").json()
assert "stage_statuses" in j and j["review"]["stage"] == "research"
print("OK: signature poll active, unconditional 2s reload removed, typing guard + banner present")

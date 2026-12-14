"""Quick check: preview stills render + serve from the web app on the smoke job."""
import os
import re
import sys

os.environ["ANIM_FAKE_LLM"] = "1"
sys.path.insert(0, "src")

from fastapi.testclient import TestClient

from anim_director.webapp import app

app.state.settings = None
c = TestClient(app)
job = sys.argv[1] if len(sys.argv) > 1 else "f020210644"
page = c.get(f"/jobs/{job}").text
m = re.search(rf'src="(/jobs/{job}/still/[^"]+)"', page)
print("preview img found on job page:", bool(m))
if m:
    name = m.group(1).rsplit("/", 1)[1]
    print("still route:", name, "->", c.get(m.group(1)).status_code)

"""List vision-capable models available on this Fireworks account (read-only)."""
import sys

sys.path.insert(0, "src")
import httpx

from anim_director.config import get_settings

s = get_settings()
r = httpx.get("https://api.fireworks.ai/inference/v1/models",
              headers={"Authorization": f"Bearer {s.fireworks_api_key}"}, timeout=30)
print("HTTP", r.status_code)
if r.status_code != 200:
    print(r.text[:300])
    sys.exit(0)
ids = [m["id"] for m in r.json().get("data", [])]
print(f"{len(ids)} models on this account")
default = "accounts/fireworks/models/llama4-maverick-instruct-basic"
print("configured default present:", default in ids)
for i in sorted(ids):
    print(" -", i)

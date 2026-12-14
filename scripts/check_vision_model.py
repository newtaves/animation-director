"""One-call live check: does glm-5p3-flash accept a still frame via the QA path?"""
import sys

sys.path.insert(0, "src")
import base64

from anim_director.config import get_settings
from anim_director.llm import LLMClient, fake_llm_map
from anim_director.nodes.schemas import VisionCheck

s = get_settings()
client = LLMClient(s, fake_map=None)  # REAL call
still = sys.argv[1]
b64 = base64.b64encode(open(still, "rb").read()).decode("ascii")
out = client.complete_vision_json(
    "You are a harsh animation QA reviewer. Reply with ONLY JSON: "
    "{\"pass\": bool, \"critique\": str}",
    "Does this rendered frame pass QA? Judge layout, clipping, contrast.",
    b64, VisionCheck)
print("model:", s.vision_model.rsplit("/", 1)[-1])
print("pass:", out.ok)
print("critique:", (out.critique or "(empty)")[:220])

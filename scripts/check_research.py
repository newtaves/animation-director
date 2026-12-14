"""Live check of the research web search chain: Tavily -> Exa -> ddgs."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "src")

from anim_director import telemetry
from anim_director.config import get_settings
from anim_director.nodes.stages import web_search

s = get_settings()
print("tavily key:", bool(s.tavily_api_key), "| exa key:", bool(s.exa_api_key))

for label, kwargs in (
    ("tavily", {"api_key": s.tavily_api_key, "exa_key": s.exa_api_key}),
    ("exa (tavily disabled)", {"api_key": "", "exa_key": s.exa_api_key}),
):
    tmp = Path(tempfile.mkdtemp(prefix="anim-search-"))
    telemetry.bind_job(tmp)
    try:
        rows = web_search("what happens when you go to a black hole", **kwargs)
    finally:
        telemetry.unbind_job()
    print(f"\n[{label}] snippets: {len(rows)}")
    for r in rows[:2]:
        print("  -", r["title"][:55], "|", r["body"][:90].replace("\n", " "))
    for line in (tmp / "telemetry.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e.get("kind") == "search":
            print("   ", {k: e.get(k) for k in ("provider", "results", "ok", "total", "error")})

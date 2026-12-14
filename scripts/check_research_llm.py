"""Live: research stage only (Tavily snippets -> real LLM -> FactsSpec)."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "src")

from anim_director import telemetry
from anim_director.config import get_settings
from anim_director.llm import LLMClient
from anim_director.nodes.schemas import FactsSpec
from anim_director.nodes.stages import web_search
from anim_director.prompts import RESEARCH_SYSTEM, facts_user

TOPIC = "What happens when you fall into a black hole?"
s = get_settings()
tmp = Path(tempfile.mkdtemp(prefix="anim-research-"))
telemetry.bind_job(tmp)
try:
    snippets = web_search(TOPIC, api_key=s.tavily_api_key, exa_key=s.exa_api_key)
    print("snippets:", len(snippets))
    facts = LLMClient(s).complete_json(RESEARCH_SYSTEM, facts_user(TOPIC, snippets), FactsSpec)
finally:
    telemetry.unbind_job()
print("verified:", facts.verified, "| claims:", len(facts.claims))
for c in facts.claims[:6]:
    fact = c.get("fact", "") if isinstance(c, dict) else c.fact
    print("-", fact[:150])
print("hooks:", len(facts.hooks), "| myths:", len(facts.misconceptions), "| guardrails:", len(facts.guardrails))

"""Per-scene vision QA repair loop in make_qa: only failing scenes are rewritten."""
import json

import pytest

from anim_director.config import Settings
from anim_director.engine.catalog import DEFAULT_PALETTE
from anim_director.engine.renderer import Renderer
from anim_director.nodes.stages import Deps, make_qa
from anim_director.store import JobStore

ORB = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
       "    h.draw_bg(ctx, 'space')\n"
       "    ctx.set_source_rgba(*h.C(pal['accent'])[:3], 0.9)\n"
       "    ctx.arc(540, 700, 250, 0, 6.2832)\n"
       "    ctx.fill()\n")

FIXED = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
         "    h.draw_bg(ctx, 'night')\n"
         "    h.skyline(ctx, 100, 1150, 880, 400, seed=2)\n"
         "    h.character(ctx, 540, 1120, 0.9, body=h.C(pal['accent']))\n")

BROKEN = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
          "    ctx.scale(0, 0)\n")


class StubLLM:
    """Programmable stand-in for LLMClient with recorded calls."""

    def __init__(self, vision_results, repaired_scene=None, repaired_schema=None):
        self.vision_results = list(vision_results)  # consumed in call order
        self.repaired_scene = repaired_scene
        self.repaired_schema = repaired_schema
        self.repair_calls: list[str] = []

    def complete_vision_json(self, system, text, image_b64, schema, max_retries=1):
        return schema.model_validate(self.vision_results.pop(0))

    def complete_json(self, system, user, schema, **kw):
        self.repair_calls.append(user)
        return self.repaired_schema.model_validate(self.repaired_scene)


def make_spec(code_scene1: str) -> dict:
    return {"title": "t", "total": 6.0, "captions": False, "whips": [],
            "palette": dict(DEFAULT_PALETTE),
            "scenes": [
                {"type": "custom", "start": 0.0, "end": 3.0, "bg": "space", "code": ORB},
                {"type": "custom", "start": 3.0, "end": 6.0, "bg": "night", "code": code_scene1},
            ]}


@pytest.fixture
def qa_env(tmp_path):
    settings = Settings(jobs_dir=tmp_path / "jobs", qa_vision=True)
    store = JobStore(settings)
    job = store.create("repair test", tiny=True)
    spec = make_spec(ORB)
    timings = {"words": [], "sentences": [
        {"i": 0, "text": "the orb glows.", "t0": 0.2, "t1": 3.0},
        {"i": 1, "text": "then the city rises.", "t0": 3.0, "t1": 5.8}]}
    r = Renderer(spec, [], 270, 480, 30)
    stills = store.artifacts_dir(job) / "stills"
    stills.mkdir(parents=True, exist_ok=True)
    times = [1.5, 4.5]
    paths = [r.render_still(t, stills / f"qa_{t:08.2f}.png") for t in times]
    manifest = {"times": times, "files": [p.name for p in paths],
                "sha256": ["x" * 64, "y" * 64]}
    (stills / "manifest.json").write_text(json.dumps(manifest))
    state = {"job_id": job, "tiny": True, "scene_spec": spec, "timings": timings,
             "artifacts": {}, "revisions": {}, "script": {"sentences": []}}
    return settings, store, job, state, stills


def test_only_failing_scene_is_repaired(qa_env):
    settings, store, job, state, stills = qa_env
    llm = StubLLM(vision_results=[{"pass": True, "critique": ""},
                                  {"pass": False, "critique": "looks like a bare oval"},
                                  {"pass": True, "critique": ""}],   # round 2 re-check: pass
                  repaired_scene={"type": "custom", "start": 3.0, "end": 6.0,
                                  "bg": "night", "code": FIXED},
                  repaired_schema=None)  # set below to avoid import at class def
    from anim_director.engine.catalog import Scene
    llm.repaired_schema = Scene
    out = make_qa(Deps(settings=settings, store=store, llm=llm))(state)

    assert len(llm.repair_calls) == 1, "exactly one scene rewrite"
    prompt = llm.repair_calls[0]
    assert "bare oval" in prompt and "then the city rises." in prompt
    assert ORB.splitlines()[2] in prompt        # the FAILING scene's code was sent
    spec = state["scene_spec"]
    assert spec["scenes"][0]["code"] == ORB, "passing scene must be untouched"
    assert spec["scenes"][1]["code"] == FIXED, "failing scene must be replaced"
    assert out["scene_spec"] is spec
    assert out["qa_report"]["verdict"] == "pass"
    assert out["qa_report"]["repairs"][0]["scene"] == 1
    manifest = json.loads((stills / "manifest.json").read_text())
    assert manifest["sha256"][1] != "y" * 64, "repaired still re-rendered + re-hashed"
    assert manifest["sha256"][0] == "x" * 64, "passing still untouched"
    assert (store.artifact_path(job, "silent.mp4")).exists(), "silent re-rendered after repair"
    assert (store.artifact_path(job, "scene_spec.json")).exists()


def test_all_passing_makes_no_repair_calls(qa_env):
    settings, store, job, state, stills = qa_env
    llm = StubLLM(vision_results=[{"pass": True, "critique": ""},
                                  {"pass": True, "critique": ""}])
    from anim_director.engine.catalog import Scene
    llm.repaired_schema = Scene
    out = make_qa(Deps(settings=settings, store=store, llm=llm))(state)
    assert llm.repair_calls == []
    assert out["qa_report"]["repairs"] == []
    assert out["qa_report"]["verdict"] == "pass"
    assert state["scene_spec"]["scenes"][0]["code"] == ORB
    assert state["scene_spec"]["scenes"][1]["code"] == ORB


def test_broken_repair_is_recorded_not_fatal(qa_env):
    settings, store, job, state, stills = qa_env
    from anim_director.engine.catalog import Scene
    llm = StubLLM(vision_results=[{"pass": True, "critique": ""},
                                  {"pass": False, "critique": "empty frame"}],
                  repaired_scene={"type": "custom", "start": 3.0, "end": 6.0,
                                  "bg": "night", "code": BROKEN},
                  repaired_schema=Scene)
    out = make_qa(Deps(settings=settings, store=store, llm=llm))(state)
    assert len(llm.repair_calls) == 1, "broken repair: one attempt, no successful re-check"
    assert all(not rp["ok"] for rp in out["qa_report"]["repairs"])
    assert state["scene_spec"]["scenes"][1]["code"] == ORB, "broken repair must be rejected"
    assert out["qa_report"]["verdict"] == "fix", "unresolved vision failures -> fix"
    assert out["feedback"], "unresolved failures feed the storyboard auto-fix loop"

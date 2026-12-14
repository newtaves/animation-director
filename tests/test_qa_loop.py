"""QA is a critic: it diagnoses, the owners rewrite. Targeted loop + graph routing."""
import json

from anim_director.engine.catalog import DEFAULT_PALETTE
from anim_director.engine.renderer import Renderer
from anim_director.nodes.stages import Deps, make_qa, make_shot_list, make_storyboard

ORB = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
       "    h.draw_bg(ctx, 'space')\n"
       "    ctx.set_source_rgba(*h.C(pal['accent'])[:3], 0.9)\n"
       "    ctx.arc(540, 700, 250, 0, 6.2832)\n"
       "    ctx.fill()\n")

CITY = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
        "    h.draw_bg(ctx, 'night')\n"
        "    h.skyline(ctx, 100, 1150, 880, 400, seed=2)\n"
        "    h.character(ctx, 540, 1120, 0.9, body=h.C(pal['accent']))\n")

FIXED = ("def draw(ctx, t, lt, dur, p, pal, h):\n"
         "    h.draw_bg(ctx, 'night')\n"
         "    h.skyline(ctx, 100, 1150, 880, 400, seed=7)\n"
         "    h.character(ctx, 540, 980, 0.9, body=h.C(pal['cool']))\n")


class StubVision:
    """Vision results consumed in still order; code calls are forbidden."""

    def __init__(self, results, settings):
        self.results = list(results)
        self.settings = settings
        self.vision_calls = 0
        self.code_calls = 0

    def complete_vision_json(self, system, text, image_b64, schema, max_retries=1):
        self.vision_calls += 1
        return schema.model_validate(self.results.pop(0))

    def complete_json(self, *a, **kw):
        self.code_calls += 1
        raise AssertionError("QA must never write code")


def _qa_env(tmp_path, settings, store, n=3):
    job = store.create("qa loop", tiny=True)
    scenes = []
    for i in range(n):
        code = ORB if i % 2 == 0 else CITY
        scenes.append({"type": "custom", "start": float(i * 2), "end": float(i * 2 + 2),
                       "bg": "space" if i % 2 == 0 else "night", "code": code})
    spec = {"title": "t", "total": float(n * 2), "captions": False, "whips": [],
            "palette": dict(DEFAULT_PALETTE), "scenes": scenes}
    plan = {"title": "t", "whips": [], "palette": {},
            "scenes": [{"start": s["start"], "end": s["end"], "bg": s["bg"],
                        "brief": f"brief {i}"} for i, s in enumerate(scenes)]}
    timings = {"words": [], "sentences": [
        {"i": i, "text": f"line {i}", "t0": i * 2 + 0.1, "t1": i * 2 + 1.9}
        for i in range(n)]}
    r = Renderer(spec, [], 270, 480, 12)
    stills = store.artifacts_dir(job) / "stills"
    stills.mkdir(parents=True, exist_ok=True)
    files, times = [], []
    for i, sc in enumerate(scenes):
        t = (sc["start"] + sc["end"]) / 2
        times.append(t)
        files.append(r.render_still(t, stills / f"scene_{i:02d}.png").name)
    (stills / "manifest.json").write_text(json.dumps(
        {"scenes": list(range(n)), "times": times, "files": files,
         "sha256": ["x" * 64] * n}))
    state = {"job_id": job, "tiny": True, "scene_spec": spec, "shot_plan": plan,
             "timings": timings, "artifacts": {}, "revisions": {}, "qa_rounds": 0}
    return job, state, stills


def test_qa_diagnoses_and_routes_without_touching_code(tmp_path, settings, store):
    job, state, stills = _qa_env(tmp_path, settings, store)
    before = json.dumps(state["scene_spec"], sort_keys=True)
    llm = StubVision([
        {"pass": True, "scope": "code", "critique": ""},
        {"pass": False, "scope": "code",
         "critique": "character overlaps the caption band; move it up"},
        {"pass": False, "scope": "concept",
         "critique": "plain globe doesn't show the wave; show it hitting a skyline"},
    ], settings)
    out = make_qa(Deps(settings=settings, store=store, llm=llm))(state)

    assert llm.code_calls == 0, "the critic never writes code"
    rep = out["qa_report"]
    assert rep["verdict"] == "fix" and rep["round"] == 1
    assert [(i["scene"], i["scope"]) for i in rep["issues"]] == [(1, "code"), (2, "concept")]
    assert out["target_scenes"] == [1, 2]
    assert out["concept_scenes"] == [2], "concept wins the routing decision"
    assert out["qa_rounds"] == 1
    assert json.dumps(state["scene_spec"], sort_keys=True) == before, "spec untouched by QA"
    assert list(stills.glob("scene_*.png")), "stills are the QA input"
    assert not (store.artifact_path(job, "silent.mp4")).exists()


def test_qa_stops_at_round_cap(tmp_path, settings, store):
    job, state, _ = _qa_env(tmp_path, settings, store)
    state["qa_rounds"] = settings.qa_max_rounds
    llm = StubVision([{"pass": False, "scope": "code", "critique": "still bad"}] * 3, settings)
    out = make_qa(Deps(settings=settings, store=store, llm=llm))(state)
    assert out["qa_report"]["verdict"] == "fix"
    assert out["target_scenes"] == [], "cap reached: human decides, no more auto loops"
    assert "human review" in out["qa_report"]["summary"]


def test_qa_degrades_when_vision_unavailable(tmp_path, settings, store):
    job, state, _ = _qa_env(tmp_path, settings, store, n=1)

    class Broken:
        def complete_vision_json(self, *a, **kw):
            raise RuntimeError("vision timeout")

    out = make_qa(Deps(settings=settings, store=store, llm=Broken()))(state)
    assert out["qa_report"]["verdict"] == "pass", "infra failure must not loop code rewrites"
    assert out["qa_report"]["unchecked"]
    assert out["target_scenes"] == []


def test_storyboard_rewrites_only_targeted_scenes(tmp_path, settings, store):
    job = store.create("targeted sb", tiny=True)
    plan = {"title": "t", "whips": [], "palette": {}, "scenes": [
        {"start": 0.0, "end": 3.0, "bg": "space", "brief": "an orb"},
        {"start": 3.0, "end": 6.0, "bg": "night", "brief": "a city"}]}
    spec = {"title": "t", "total": 6.0, "whips": [], "palette": dict(DEFAULT_PALETTE),
            "scenes": [{"type": "custom", "start": 0.0, "end": 3.0, "bg": "space", "code": ORB},
                       {"type": "custom", "start": 3.0, "end": 6.0, "bg": "night", "code": CITY}]}
    state = {"job_id": job, "topic": "t", "timings": {"sentences": [
        {"t0": 0.0, "t1": 3.0, "text": "a"}, {"t0": 3.0, "t1": 6.0, "text": "b"}]},
        "duration": 6.0, "artifacts": {}, "revisions": {}, "manual_edit": False,
        "shot_plan": plan, "scene_spec": spec, "target_scenes": [1],
        "concept_scenes": [], "scene_directives": {1: "move the character up"}}

    class Code:
        def __init__(self):
            self.users = []

        def complete_json(self, system, user, schema, **kw):
            self.users.append(user)
            return schema.model_validate({"code": FIXED})

    stub = Code()
    out = make_storyboard(Deps(settings=settings, store=store, llm=stub))(state)
    assert len(stub.users) == 1, "only scene 1 rewritten"
    assert "move the character up" in stub.users[0]
    assert "brief 0" not in stub.users[0] and "an orb" not in stub.users[0]
    assert out["scene_spec"]["scenes"][0]["code"] == ORB, "passing scene byte-identical"
    assert out["scene_spec"]["scenes"][1]["code"] == FIXED
    assert out["stage_statuses"]["storyboard"] == "approved"
    assert "previews" not in out["artifacts"]


def test_shot_list_rewrites_only_concept_scenes(tmp_path, settings, store):
    from anim_director.nodes.schemas import Shot

    job = store.create("targeted sl", tiny=True)
    plan = {"title": "t", "whips": [], "palette": {}, "scenes": [
        {"start": 0.0, "end": 3.0, "bg": "space", "brief": "an orb"},
        {"start": 3.0, "end": 6.0, "bg": "space", "brief": "a plain globe"}]}
    state = {"job_id": job, "topic": "tsunami", "timings": {"sentences": [
        {"t0": 0.0, "t1": 3.0, "text": "a"}, {"t0": 3.0, "t1": 6.0, "text": "the wave hits"}]},
        "duration": 6.0, "artifacts": {}, "revisions": {}, "manual_edit": False,
        "shot_plan": plan, "target_scenes": [1], "concept_scenes": [1],
        "scene_directives": {1: "show the wave hitting a lit skyline"}}

    class Planner:
        def __init__(self):
            self.calls = 0

        def complete_json(self, system, user, schema, **kw):
            assert schema is Shot
            self.calls += 1
            return schema.model_validate({"start": 99.0, "end": 100.0, "bg": "night",
                                          "brief": "a giant wave crashes into a lit skyline"})

    stub = Planner()
    out = make_shot_list(Deps(settings=settings, store=store, llm=stub))(state)
    assert stub.calls == 1
    scenes = out["shot_plan"]["scenes"]
    assert scenes[0] == plan["scenes"][0], "passing shot untouched"
    assert scenes[1]["brief"].startswith("a giant wave")
    assert scenes[1]["bg"] == "night"
    assert (scenes[1]["start"], scenes[1]["end"]) == (3.0, 6.0), "timing frozen for audio"


def test_graph_routing_qa_loop_and_gate_revise():
    from anim_director.graph import _qa_edits, _qa_gate_next, _qa_next

    assert _qa_next({"qa_report": {"verdict": "pass"}}) == "gate_qa"
    assert _qa_next({"qa_report": {"verdict": "fix"}, "target_scenes": [1],
                     "concept_scenes": []}) == "storyboard"
    assert _qa_next({"qa_report": {"verdict": "fix"}, "target_scenes": [1, 2],
                     "concept_scenes": [2]}) == "shot_list"
    assert _qa_next({"qa_report": {"verdict": "fix"}, "target_scenes": []}) == "gate_qa"

    decision = {"action": "revise", "edits": [
        {"scene": 4, "mode": "replace_concept", "instruction": "new idea"},
        {"scene": 8, "mode": "tweak_code", "instruction": "fix layout"}]}
    targets, concept, directives = _qa_edits(decision)
    assert targets == [4, 8] and concept == [4]
    assert directives[8] == "fix layout"
    assert _qa_gate_next({"last_decision": decision, "concept_scenes": [4]}) == "shot_list"
    assert _qa_gate_next({"last_decision": {"action": "revise"}, "concept_scenes": []}) == "storyboard"
    assert _qa_gate_next({"last_decision": {"action": "approve"}}) == "encode"

"""Fireworks LLM client with structured-output retries and a fake mode for tests."""
import base64
import json
import re
from pathlib import Path

from pydantic import BaseModel, ValidationError

from .config import Settings


def _fix_mojibake(text: str) -> str:
    """Repair UTF-8-as-Latin1 mojibake that some models emit inside JSON strings."""
    if "â" not in text and "Ã" not in text:
        return text
    try:
        return text.encode("latin-1", "ignore").decode("utf-8", "ignore")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _extract_json(content: str) -> dict:
    content = _fix_mojibake(content.strip())
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            return json.loads(content[start: end + 1])
        raise


class LLMClient:
    """Chat model wrapper. All creative outputs go through here as validated pydantic models."""

    def __init__(self, settings: Settings, fake_map: dict | None = None):
        self.settings = settings
        self.fake_map = fake_map  # schema name -> callable(system, user) -> dict
        self._model = None
        self.calls: list[dict] = []

    @property
    def model(self):
        if self._model is None:
            from langchain_fireworks import ChatFireworks
            s = self.settings
            self._model = ChatFireworks(
                model=s.fireworks_model,
                api_key=s.fireworks_api_key,
                temperature=s.fireworks_temperature,
                max_tokens=s.fireworks_max_tokens,
                model_kwargs={"top_k": s.fireworks_top_k},
                timeout=s.llm_timeout,
                max_retries=2,
            )
        return self._model

    def _message(self, system: str, user: str, images: list[Path] | None):
        content: list | str
        if images:
            parts = [{"type": "text", "text": user}]
            for p in images:
                b64 = base64.b64encode(Path(p).read_bytes()).decode("ascii")
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            content = parts
        else:
            content = user
        return [("system", system), ("human", content)]

    def complete_json(self, system: str, user: str, schema: type[BaseModel],
                      images: list[Path] | None = None, max_retries: int = 2):
        """Ask the model for JSON matching `schema`; retries include the validation error."""
        if self.fake_map and schema.__name__ in self.fake_map:
            data = self.fake_map[schema.__name__](system, user)
            return schema.model_validate(data)
        messages = self._message(system, user, images)
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            resp = self.model.invoke(messages)
            raw = resp.content
            if isinstance(raw, list):
                raw = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw)
            self.calls.append({"schema": schema.__name__, "attempt": attempt, "chars": len(str(raw))})
            try:
                return schema.model_validate(_extract_json(raw))
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                err = str(exc)[:1200]
                messages = messages + [
                    ("human", f"Your previous reply was not valid against the schema:\n{err}\n"
                              f"Reply again with ONLY corrected JSON."),
                ]
        raise RuntimeError(f"LLM could not produce valid {schema.__name__}: {last_error}")


# ---------------- fake model (offline tests / dev) ----------------
def fake_llm_map() -> dict:
    from .engine.catalog import SceneSpec
    from .nodes.schemas import (AudioSpec, FactsSpec, QaReport, ScriptSpec)

    def _input_json(user: str) -> dict:
        m = re.search(r"INPUT_JSON:\s*(\{.*\})\s*$", user, re.S)
        return json.loads(m.group(1)) if m else {}

    def facts(system, user):
        return {"claims": [{"fact": "Lightning flashes about 44 times per second worldwide.",
                            "source": "reference"}],
                "guardrails": ["stick to the verified claims above"], "verified": True}

    def script(system, user):
        return {"title": _input_json(user).get("topic", "test")[:60],
                "sentences": [
                    {"text": "Forty-four times a second, lightning hits somewhere on Earth.", "hint": "globe"},
                    {"text": "But what if every single bolt hit the exact same spot?", "hint": "target"},
                    {"text": "You'd picture one blinding flash, then a crater.", "hint": "expectation"},
                    {"text": "But the real disaster is that it never stops.", "hint": "strobe"},
                    {"text": "Each strike dumps about a billion joules of energy.", "hint": "battery"},
                    {"text": "That is thirty nuclear reactors aimed at one point.", "hint": "gauge"},
                    {"text": "Sand melts, then boils, then turns to glowing glass.", "hint": "fulgurite"},
                    {"text": "The rock below vaporizes into superheated plasma.", "hint": "plasma"},
                    {"text": "The heat drills downward, deeper and deeper.", "hint": "drill"},
                    {"text": "Until the ground erupts: glass, steam, and light.", "hint": "eruption"},
                    {"text": "A lightning volcano.", "hint": "finale"},
                ]}

    def storyboard(system, user):
        data = _input_json(user)
        sentences = data.get("sentences", [])
        cuts = data.get("cuts", [])
        total = float(data.get("total", 10.0))
        bounds = [s["t0"] for s in sentences] + [total]
        bgs = ["space", "sky", "lab", "dusk", "ground", "gradient", "space"]
        el_sets = [
            [{"type": "orb", "x": 540, "y": 700, "size": 420, "motion": "pulse", "color": "accent"}],
            [{"type": "bolt", "x": 540, "y": 640, "size": 620, "motion": "flicker", "color": "accent"},
             {"type": "rings", "x": 540, "y": 1020, "size": 320, "color": "danger", "motion": "spin"}],
            [{"type": "stick_figure", "x": 700, "y": 1080, "size": 300, "color": "cool"},
             {"type": "card", "x": 300, "y": 560, "size": 320, "params": {"lines": ["idea one", "idea two"]}}],
            [{"type": "bar", "x": 540, "y": 700, "size": 640, "motion": "grow", "color": "accent2"}],
            [{"type": "gauge", "x": 320, "y": 640, "size": 340, "color": "danger"},
             {"type": "grid", "x": 770, "y": 620, "size": 420, "color": "cool", "params": {"count": 12}}],
            [{"type": "cross_section", "x": 540, "y": 900, "size": 720, "color": "accent"},
             {"type": "column", "x": 540, "y": 900, "size": 520, "color": "cool", "motion": "flicker"}],
            [{"type": "cone", "x": 540, "y": 1120, "size": 520, "motion": "grow", "color": "accent2"},
             {"type": "particles", "x": 540, "y": 680, "size": 420, "color": "white", "params": {"count": 20}}],
        ]
        scenes = []
        for i, s_ in enumerate(sentences):
            els = [dict(e) for e in el_sets[i % len(el_sets)]]
            scenes.append({"type": "generic", "start": bounds[i], "end": bounds[i + 1],
                           "bg": bgs[i % len(bgs)], "elements": els,
                           "header": s_["text"][:32], "subhead": "", "chip": "", "note": ""})
        if not scenes:
            scenes = [{"type": "generic", "start": 0.0, "end": total, "bg": "lab",
                       "elements": [{"type": "orb", "x": 540, "y": 700, "size": 400}],
                       "header": "TEST", "subhead": "", "chip": "", "note": ""}]
        whips = [float(c) for c in cuts[1::2]]
        return SceneSpec(title="fake", total=total, scenes=scenes, whips=whips).model_dump()

    def audio(system, user):
        data = _input_json(user)
        from .engine.synth import default_audio_spec
        timings = {"sentences": data.get("sentences", [])}
        return default_audio_spec(timings, float(data.get("total", 10.0)))

    def qa(system, user):
        det = _input_json(user).get("deterministic", {"issues": []})
        verdict = "pass" if not det.get("issues") else "fix"
        return {"verdict": verdict, "summary": "fake triage",
                "issues": det.get("issues", [])}

    return {"FactsSpec": facts, "ScriptSpec": script, "SceneSpec": storyboard,
            "AudioSpec": audio, "QaReport": qa}

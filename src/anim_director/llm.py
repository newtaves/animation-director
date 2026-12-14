"""Fireworks LLM client with structured-output retries and a fake mode for tests."""
import base64
import json
import re
import time
from pathlib import Path

from pydantic import BaseModel, ValidationError

from . import telemetry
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
        self._vision = None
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
            t0 = time.time()
            try:
                out = schema.model_validate(self.fake_map[schema.__name__](system, user))
                telemetry.record_llm(schema.__name__, 0, time.time() - t0, system + user,
                                     json.dumps(out.model_dump(), ensure_ascii=False),
                                     out.model_dump(), None, model=self.settings.fireworks_model, fake=True)
                return out
            except Exception as exc:  # noqa: BLE001 — fake maps are code too
                telemetry.record_llm(schema.__name__, 0, time.time() - t0, system + user, "",
                                     None, str(exc)[:600], model="fake", fake=True)
                raise
        messages = self._message(system, user, images)
        prompt = f"{system}\n{user}" + (f"\n[{len(images)} image(s)]" if images else "")
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            t0 = time.time()
            resp = self.model.invoke(messages)
            dt = time.time() - t0
            raw = resp.content
            if isinstance(raw, list):
                raw = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw)
            self.calls.append({"schema": schema.__name__, "attempt": attempt, "chars": len(str(raw))})
            usage = telemetry.extract_usage(resp)
            try:
                out = schema.model_validate(_extract_json(raw))
                telemetry.record_llm(schema.__name__, attempt, dt, prompt, str(raw),
                                     out.model_dump(), None, model=self.settings.fireworks_model, usage=usage)
                return out
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                err = str(exc)[:1200]
                telemetry.record_llm(schema.__name__, attempt, dt, prompt, str(raw),
                                     None, err[:600], model=self.settings.fireworks_model, usage=usage)
                messages = messages + [
                    ("human", f"Your previous reply was not valid against the schema:\n{err}\n"
                              f"Reply again with ONLY corrected JSON."),
                ]
        raise RuntimeError(f"LLM could not produce valid {schema.__name__}: {last_error}")

    def complete_vision_json(self, system: str, text: str, image_b64: str,
                             schema: type[BaseModel], max_retries: int = 1):
        """Ask the vision model about one image; returns a validated pydantic model."""
        if self.fake_map and schema.__name__ in self.fake_map:
            t0 = time.time()
            out = schema.model_validate(self.fake_map[schema.__name__](system, text))
            telemetry.record_llm(schema.__name__, 0, time.time() - t0, system + text,
                                 json.dumps(out.model_dump(), ensure_ascii=False),
                                 out.model_dump(), None, model=self.settings.vision_model,
                                 fake=True)
            return out
        vision = self._vision_model()
        messages = [("system", system),
                    ("human", [{"type": "text", "text": text},
                               {"type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{image_b64}"}}])]
        prompt = f"{system}\n{text}\n[1 image, {len(image_b64)} b64 chars]"
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            t0 = time.time()
            resp = vision.invoke(messages)
            dt = time.time() - t0
            raw = resp.content
            if isinstance(raw, list):
                raw = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw)
            self.calls.append({"schema": schema.__name__, "attempt": attempt, "chars": len(str(raw))})
            usage = telemetry.extract_usage(resp)
            try:
                out = schema.model_validate(_extract_json(raw))
                telemetry.record_llm(schema.__name__, attempt, dt, prompt, str(raw),
                                     out.model_dump(), None, model=self.settings.vision_model, usage=usage)
                return out
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                telemetry.record_llm(schema.__name__, attempt, dt, prompt, str(raw),
                                     None, str(exc)[:600], model=self.settings.vision_model, usage=usage)
                messages = messages + [
                    ("human", f"Your previous reply was not valid JSON against the schema:\n"
                              f"{str(exc)[:600]}\nReply again with ONLY corrected JSON."),
                ]
        raise RuntimeError(f"vision LLM could not produce valid {schema.__name__}: {last_error}")

    def _vision_model(self):
        if self._vision is None:
            from langchain_fireworks import ChatFireworks
            s = self.settings
            self._vision = ChatFireworks(
                model=s.vision_model,
                api_key=s.fireworks_api_key,
                temperature=0.2,
                max_tokens=min(s.fireworks_max_tokens, 8192),
                timeout=s.llm_timeout,
                max_retries=2,
            )
        return self._vision


# ---------------- fake model (offline tests / dev) ----------------
def fake_llm_map() -> dict:
    from .nodes.schemas import (AudioSpec, FactsSpec, QaReport, SceneCode, ScenePlan,
                                ScriptSpec)

    def _input_json(user: str) -> dict:
        """Parse the INPUT_JSON payload — the FIRST balanced object after the marker,
        ignoring anything appended after it (e.g. a previous-spec revision block)."""
        m = re.search(r"INPUT_JSON:", user)
        if not m:
            return {}
        tail = user[m.end():]
        i = tail.find("{")
        if i < 0:
            return {}
        try:
            obj, _ = json.JSONDecoder().raw_decode(tail[i:])
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}

    def facts(system, user):
        return {"claims": [{"fact": "Lightning flashes about 44 times per second worldwide.",
                            "source": "reference"}],
                "hooks": ["open on the most surprising claim"],
                "misconceptions": ["MYTH: x — actually: y"],
                "analogies": ["a mountain in a teaspoon"],
                "guardrails": ["stick to the researched claims above"], "verified": True}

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

    FAKE_CODES = [
        # pulsing orb with orbiting moon
        ("def draw(ctx, t, lt, dur, p, pal, h):\n"
         "    h.draw_bg(ctx, 'space')\n"
         "    r = h.lerp(150, 330, h.ease_in_out(p))\n"
         "    glow = h.C(pal['accent'])\n"
         "    ctx.set_source_rgba(glow[0], glow[1], glow[2], 0.25)\n"
         "    ctx.arc(540, 720, r * 1.5, 0, 6.2832); ctx.fill()\n"
         "    ctx.set_source_rgba(glow[0], glow[1], glow[2], 0.95)\n"
         "    ctx.arc(540, 720, r, 0, 6.2832); ctx.fill()\n"
         "    ma = t * 2.1\n"
         "    mx, my = 540 + h.math.cos(ma) * 430, 720 + h.math.sin(ma) * 200\n"
         "    ctx.set_source_rgba(0.95, 0.95, 1, 1)\n"
         "    ctx.arc(mx, my, 42, 0, 6.2832); ctx.fill()\n"
         "    h.text(ctx, 'orbital!', 540, 340, 54, (1, 1, 1, 0.95))\n"),
        # city skyline at dusk with figure
        ("def draw(ctx, t, lt, dur, p, pal, h):\n"
         "    h.draw_bg(ctx, 'night')\n"
         "    h.skyline(ctx, 70, 1180, 940, 430, seed=5, lit=True, col=h.C(pal['night']))\n"
         "    y = h.lerp(1180, 900, h.ease_out_back(p))\n"
         "    h.character(ctx, 540, y, 0.95, body=h.C(pal['accent']))\n"
         "    h.text(ctx, 'the city never stops', 540, 300, 44, (1, 1, 1, 0.9))\n"),
        # globe with continents + progress ring
        ("def draw(ctx, t, lt, dur, p, pal, h):\n"
         "    h.draw_bg(ctx, 'gradient')\n"
         "    h.earth_curved(ctx, 540, 660, 240, rot=lt * 0.5)\n"
         "    ctx.set_source_rgba(*h.C(pal['accent2'])[:3], 0.9)\n"
         "    ctx.set_line_width(18)\n"
         "    ctx.arc(540, 660, 320, -1.5708, -1.5708 + 6.2832 * p); ctx.stroke()\n"
         "    h.chip(ctx, f'{int(p * 100)} percent', 540, 1100, 40, h.C(pal['accent']), (0,0,0,1))\n"),
    ]
    FAKE_BGS = ["space", "night", "gradient"]

    def shotplan(system, user):
        data = _input_json(user)
        sentences = data.get("sentences", [])
        total = float(data.get("total", 10.0))
        bounds = [s["t0"] for s in sentences] + [total]
        if not bounds or len(bounds) < 2:
            bounds = [0.0, total]
        scenes = [{"start": bounds[i], "end": bounds[i + 1],
                   "bg": FAKE_BGS[i % len(FAKE_BGS)],
                   "brief": sentences[i].get("hint", "a stick figure reacts") if i < len(sentences)
                   else "a stick figure reacts"}
                  for i in range(len(bounds) - 1)]
        whips = [float(c) for c in data.get("cuts", [])[1::2]]
        return {"title": "fake", "scenes": scenes, "whips": whips, "palette": {}}

    def scancode(system, user):
        i = _input_json(user).get("shot_index", 0)
        return {"code": FAKE_CODES[int(i) % len(FAKE_CODES)]}

    def audio(system, user):
        data = _input_json(user)
        from .engine.synth import default_audio_spec
        timings = {"sentences": data.get("sentences", [])}
        return default_audio_spec(timings, float(data.get("total", 10.0)))

    def shot(system, user):
        data = _input_json(user)
        s = dict(data.get("shot") or {})
        s["brief"] = (data.get("instruction") or "a revised visual idea")[:300]
        return s

    def visioncheck(system, user):
        return {"pass": True, "scope": "code", "critique": ""}

    return {"FactsSpec": facts, "ScriptSpec": script, "ScenePlan": shotplan,
            "SceneCode": scancode, "AudioSpec": audio,
            "Shot": shot, "VisionCheck": visioncheck}

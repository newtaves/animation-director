"""Pydantic schemas for every LLM-produced artifact."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FactsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[dict] = Field(min_length=1, description="[{fact, source}]")
    hooks: list[str] = Field(default_factory=list, description="candidate openings/angles")
    misconceptions: list[str] = Field(default_factory=list, description='"MYTH: x — actually: y"')
    analogies: list[str] = Field(default_factory=list)
    guardrails: list[str] = Field(default_factory=list)
    verified: bool = False


class ScriptSentence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    hint: str = ""


class ScriptSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    sentences: list[ScriptSentence] = Field(min_length=8, max_length=12)

    @property
    def word_count(self) -> int:
        return sum(len(s.text.split()) for s in self.sentences)


class Shot(BaseModel):
    """One planned shot: a time range, a background, and a one-line visual brief."""
    model_config = ConfigDict(extra="forbid")
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    bg: str = "flat"
    brief: str = Field(min_length=3, max_length=300,
                       description="what the viewer SEES in this shot, one vivid line")

    @field_validator("bg")
    @classmethod
    def known_bg(cls, v: str) -> str:
        from ..engine.catalog import BG_TYPES
        if v not in BG_TYPES:
            raise ValueError(f"unknown bg {v!r}; must be one of {BG_TYPES}")
        return v


class ScenePlan(BaseModel):
    """Shot list: the visual plan for the whole reel, before any code is written."""
    model_config = ConfigDict(extra="forbid")
    title: str
    scenes: list[Shot] = Field(min_length=1, max_length=14)
    whips: list[float] = Field(default_factory=list)
    palette: dict[str, str] = Field(default_factory=dict)

    @field_validator("palette")
    @classmethod
    def hex_colors(cls, v: dict[str, str]) -> dict[str, str]:
        from ..engine.catalog import _HEX_RE
        for k, c in v.items():
            if not _HEX_RE.match(c):
                raise ValueError(f"palette[{k!r}] = {c!r} is not a hex color")
        return v


class SceneCode(BaseModel):
    """The `code` payload for ONE scene, produced by a dedicated per-scene call."""
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=8000)


class Cue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["whoosh", "thunder", "zap", "pop", "chime", "glock", "riser", "impact", "heartbeat"]
    t: float = Field(ge=0)
    gain: float = Field(default=0.5, ge=0.0, le=1.0)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    params: dict = Field(default_factory=dict)


class ChordSeg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    name: Literal["Dm", "F", "Bb", "Gm", "A", "D", "C", "G", "Am", "Em", "Cm", "Fm"]


class VisionCheck(BaseModel):
    """Verdict from the vision QA review of one rendered still.

    `scope` tells the router who must act:
    - "code": the idea is right, the drawing is wrong (layout, overlap, contrast,
      clipping, placeholder shapes). The scene coder rewrites this scene's code.
    - "concept": the scene does not show the idea at all. The shot planner replaces
      the brief, then the scene coder draws the new concept.
    """
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    ok: bool = Field(alias="pass")
    scope: Literal["code", "concept"] = "code"
    critique: str = ""


class AudioSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chords: list[ChordSeg] = Field(min_length=1)
    cues: list[Cue] = Field(min_length=3)
    duck_depth: float = Field(default=0.55, ge=0.0, le=0.8)
    pad_gain: float = Field(default=0.16, ge=0.0, le=0.4)
    pizz_gain: float = Field(default=0.32, ge=0.0, le=0.6)


class QaIssue(BaseModel):
    """One scene-level deficiency found by the vision critic (QA never writes code)."""
    model_config = ConfigDict(extra="forbid")
    scene: int = Field(ge=0)
    scope: Literal["code", "concept"] = "code"
    instruction: str = Field(min_length=1,
                             description="concrete, actionable fix for the scene owner")


class QaReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["pass", "fix"]
    summary: str
    round: int = 0
    issues: list[QaIssue] = Field(default_factory=list)

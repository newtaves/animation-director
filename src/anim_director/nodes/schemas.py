"""Pydantic schemas for every LLM-produced artifact."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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
    """Verdict from the vision QA review of one rendered still."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    ok: bool = Field(alias="pass")
    critique: str = ""


class AudioSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chords: list[ChordSeg] = Field(min_length=1)
    cues: list[Cue] = Field(min_length=3)
    duck_depth: float = Field(default=0.55, ge=0.0, le=0.8)
    pad_gain: float = Field(default=0.16, ge=0.0, le=0.4)
    pizz_gain: float = Field(default=0.32, ge=0.0, le=0.6)


class QaIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    still: str = ""
    severity: Literal["low", "medium", "high"] = "medium"
    note: str


class QaReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["pass", "fix"]
    summary: str
    issues: list[QaIssue] = Field(default_factory=list)

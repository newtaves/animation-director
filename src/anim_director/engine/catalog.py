"""Scene catalog: validated, LLM-editable scene spec consumed by the renderer."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BUILDER_NAMES = [
    "generic", "earth_globe", "target_strike", "expectation", "never_stops", "battery_gj",
    "reactors_gauge", "fulgurite", "plasma_column", "drill_depth", "eruption",
    "finale_title", "label_card",
]

ELEMENT_TYPES = [
    "bolt", "stick_figure", "orb", "rings", "bar", "battery", "gauge", "grid",
    "blob", "cloud", "cross_section", "column", "particles", "cone", "card", "chart",
]

COLOR_TOKENS = ["accent", "accent2", "danger", "cool", "sky", "night", "ink", "paper", "white"]

BG_TYPES = ["flat", "gradient", "sky", "ground", "space", "dusk", "lab"]

MOTIONS = ["static", "pulse", "flicker", "grow", "spin", "drift", "rise", "shake"]

DEFAULT_PALETTE = {
    "accent": "#ffd23f",
    "accent2": "#ff7a3d",
    "danger": "#ef476f",
    "cool": "#06d6a0",
    "sky": "#8ed3f0",
    "night": "#0b1330",
}

ParamKey = Literal["label", "sublabel", "chip", "header", "note", "title_lines", "tag", "kicker"]


class Element(BaseModel):
    """One drawable object inside a generic scene (local coords are the canvas coords)."""
    model_config = ConfigDict(extra="forbid")
    type: str
    x: float = Field(default=540, ge=0, le=1080)
    y: float = Field(default=800, ge=0, le=1920)
    size: float = Field(default=300, ge=10, le=1000)
    color: str = "accent"
    motion: str = "static"
    label: str = Field(default="", max_length=40)
    phase: float = 0.0
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("type")
    @classmethod
    def known_element(cls, v: str) -> str:
        if v not in ELEMENT_TYPES:
            raise ValueError(f"unknown element type {v!r}; must be one of {ELEMENT_TYPES}")
        return v

    @field_validator("color")
    @classmethod
    def known_color(cls, v: str) -> str:
        if v not in COLOR_TOKENS:
            raise ValueError(f"unknown color token {v!r}; must be one of {COLOR_TOKENS}")
        return v

    @field_validator("motion")
    @classmethod
    def known_motion(cls, v: str) -> str:
        if v not in MOTIONS:
            raise ValueError(f"unknown motion {v!r}; must be one of {MOTIONS}")
        return v


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    params: dict[str, Any] = Field(default_factory=dict)
    # generic-scene fields (used when type == "generic")
    bg: str = "flat"
    elements: list[Element] = Field(default_factory=list, max_length=8)
    header: str = Field(default="", max_length=60)
    subhead: str = Field(default="", max_length=60)
    chip: str = Field(default="", max_length=48)
    note: str = Field(default="", max_length=60)

    @field_validator("type")
    @classmethod
    def known_builder(cls, v: str) -> str:
        if v not in BUILDER_NAMES:
            raise ValueError(f"unknown scene type {v!r}; must be 'generic' or one of {BUILDER_NAMES}")
        return v

    @field_validator("bg")
    @classmethod
    def known_bg(cls, v: str) -> str:
        if v not in BG_TYPES:
            raise ValueError(f"unknown bg {v!r}; must be one of {BG_TYPES}")
        return v

    @model_validator(mode="after")
    def generic_needs_elements(self) -> "Scene":
        if self.type == "generic" and not self.elements:
            raise ValueError("generic scenes need at least one element")
        return self


class SceneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    total: float = Field(gt=1.0, le=90.0)
    scenes: list[Scene] = Field(min_length=1, max_length=14)
    whips: list[float] = Field(default_factory=list)
    palette: dict[str, str] = Field(default_factory=dict)
    captions: bool = True

    @field_validator("palette")
    @classmethod
    def hex_colors(cls, v: dict[str, str]) -> dict[str, str]:
        for k, c in v.items():
            if not (len(c) in (6, 7) and all(ch in "0123456789abcdefABCDEF#" for ch in c)):
                raise ValueError(f"palette[{k!r}] = {c!r} is not a hex color")
        return v

    @field_validator("scenes")
    @classmethod
    def ordered(cls, scenes: list[Scene]) -> list[Scene]:
        for a, b in zip(scenes, scenes[1:]):
            if b.start < a.end - 0.35:
                raise ValueError(f"scenes overlap: {a.type} ends {a.end} > next starts {b.start}")
        return scenes


def normalize_spec(spec: SceneSpec) -> dict:
    """Clamp times to a contiguous [0, total] timeline; snap whips to nearest cut."""
    scenes = sorted(spec.scenes, key=lambda s: s.start)
    scenes[0].start = 0.0
    for a, b in zip(scenes, scenes[1:]):
        a.end = max(a.end, b.start)  # close gaps
        b.start = a.end
    scenes[-1].end = spec.total
    for s in scenes:
        if s.end <= s.start + 0.3:
            s.end = s.start + 0.3
    # propagate any end extension to the next scene's start
    for i in range(len(scenes) - 1):
        if scenes[i].end > scenes[i + 1].start:
            scenes[i + 1].start = scenes[i].end
    cuts = [s.start for s in scenes[1:]]
    whips = []
    for w in spec.whips:
        if not cuts:
            break
        nearest = min(cuts, key=lambda c: abs(c - w))
        if abs(nearest - w) <= 0.3 and nearest not in whips:
            whips.append(float(nearest))
    out = spec.model_dump()
    out["scenes"] = [s.model_dump() for s in scenes]
    out["whips"] = whips
    return out


def merge_palette(spec_dict: dict) -> dict:
    pal = dict(DEFAULT_PALETTE)
    pal.update({k: v for k, v in (spec_dict.get("palette") or {}).items()})
    spec_dict["palette"] = pal
    return spec_dict

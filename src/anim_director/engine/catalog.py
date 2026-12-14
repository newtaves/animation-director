"""Scene catalog: validated, LLM-editable scene spec consumed by the renderer."""
import ast
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BUILDER_NAMES = [
    "custom", "generic", "earth_globe", "target_strike", "expectation", "never_stops",
    "battery_gj", "reactors_gauge", "fulgurite", "plasma_column", "drill_depth",
    "eruption", "finale_title", "label_card",
]

ELEMENT_TYPES = [
    "bolt", "stick_figure", "orb", "rings", "bar", "battery", "gauge", "grid",
    "blob", "cloud", "cross_section", "column", "particles", "cone", "card", "chart",
]

COLOR_TOKENS = ["accent", "accent2", "danger", "cool", "sky", "night", "ink", "paper", "white"]

BG_TYPES = ["flat", "gradient", "sky", "ground", "space", "dusk", "lab", "night"]

MOTIONS = ["static", "pulse", "flicker", "grow", "spin", "drift", "rise", "shake"]

DEFAULT_PALETTE = {
    "accent": "#ffd23f",
    "accent2": "#ff7a3d",
    "danger": "#ef476f",
    "cool": "#06d6a0",
    "sky": "#8ed3f0",
    "night": "#0b1330",
}

_PARAM_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")
_HEX_RE = _PARAM_HEX_RE  # shared with the LLM schemas that validate palettes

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


_BANNED_BUILTINS = {
    "open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars",
    "dir", "getattr", "setattr", "delattr", "breakpoint", "input", "exit", "quit",
}
_DRAW_PARAMS = ["ctx", "t", "lt", "dur", "p", "pal", "h"]


def validate_scene_code(code: str) -> str:
    """Static sandbox check for custom scene code. Rejects imports, dunder/underscore
    attribute access, banned builtins, and anything but simple top-level definitions;
    requires a `def draw(ctx, t, lt, dur, p, pal, h)` entry point."""
    if not code or not code.strip():
        raise ValueError("custom scene needs non-empty `code` defining "
                         "def draw(ctx, t, lt, dur, p, pal, h)")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"scene code does not parse: {exc}") from None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("imports are not allowed in scene code; use only the "
                             "ctx/cairo objects and the h helpers passed to draw()")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"attribute '.{node.attr}' is not allowed in scene code")
        if isinstance(node, ast.Name) and node.id in _BANNED_BUILTINS:
            raise ValueError(f"use of {node.id!r} is not allowed in scene code")
    for node in tree.body:  # top level: defs and simple assignments only (no loops)
        if isinstance(node, ast.FunctionDef):
            continue
        if isinstance(node, ast.Assign) and all(isinstance(tg, ast.Name) for tg in node.targets):
            continue
        if isinstance(node, ast.AnnAssign):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        raise ValueError("only function definitions and simple constant assignments "
                         "are allowed at the top level of scene code")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "draw":
            args = [a.arg for a in node.args.args]
            if args != _DRAW_PARAMS:
                raise ValueError("scene code must define exactly "
                                 "def draw(ctx, t, lt, dur, p, pal, h):")
            return code
    raise ValueError("scene code must define def draw(ctx, t, lt, dur, p, pal, h):")


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str = "custom"
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    params: dict[str, Any] = Field(default_factory=dict)
    # custom-scene code (used when type == "custom")
    code: str = Field(default="", max_length=8000)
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
            raise ValueError(f"unknown scene type {v!r}; must be one of {BUILDER_NAMES}")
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

    @model_validator(mode="after")
    def custom_code_is_safe(self) -> "Scene":
        if self.type == "custom":
            validate_scene_code(self.code)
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
            if not _HEX_RE.match(c):
                raise ValueError(f"palette[{k!r}] = {c!r} is not a hex color")
        return v

    @field_validator("scenes")
    @classmethod
    def ordered(cls, scenes: list[Scene]) -> list[Scene]:
        for a, b in zip(scenes, scenes[1:]):
            if b.start < a.end - 0.35:
                raise ValueError(f"scenes overlap: {a.type} ends {a.end} > next starts {b.start}")
        return scenes


def snap_whips(whips: list[float], cuts: list[float]) -> list[float]:
    """Snap whip-pan times to the nearest scene cut (within 0.3s, deduped)."""
    out = []
    for w in whips:
        if not cuts:
            break
        nearest = min(cuts, key=lambda c: abs(c - w))
        if abs(nearest - w) <= 0.3 and nearest not in out:
            out.append(float(nearest))
    return out


def normalize_spec(spec: SceneSpec) -> dict:
    """Clamp times to a contiguous [0, total] timeline; snap whips to nearest cut."""
    scenes = sorted(spec.scenes, key=lambda s: s.start)
    scenes[0].start = 0.0
    min_dur = 0.3
    # close gaps and enforce minimum duration forward
    for a, b in zip(scenes, scenes[1:]):
        a.end = max(a.end, b.start)  # close gaps
        b.start = a.end
    for s in scenes:
        if s.end <= s.start + min_dur:
            s.end = s.start + min_dur
    # clamp the final scene to spec.total and pull earlier boundaries back if the
    # minimum-duration extensions ran past the end (otherwise scenes go negative)
    scenes[-1].end = spec.total
    for i in range(len(scenes) - 1, -1, -1):
        sc = scenes[i]
        if sc.end - sc.start < min_dur:
            sc.start = max(0.0, sc.end - min_dur)
        if i > 0:
            scenes[i - 1].end = sc.start
    cuts = [s.start for s in scenes[1:]]
    out = spec.model_dump()
    out["scenes"] = [s.model_dump() for s in scenes]
    out["whips"] = snap_whips(spec.whips, cuts)
    return out


def merge_palette(spec_dict: dict) -> dict:
    pal = dict(DEFAULT_PALETTE)
    pal.update({k: v for k, v in (spec_dict.get("palette") or {}).items()})
    spec_dict["palette"] = pal
    return spec_dict

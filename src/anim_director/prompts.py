"""Compact prompts. Every user prompt ends with an INPUT_JSON block (machine-parseable,
used by the fake LLM in tests and useful for debugging)."""
import json

FACTS_SYSTEM = """You are a fact-checker for short science explainers.
Distill the supplied search snippets into 4-8 crisp factual claims the script may use.
Only include claims supported by the snippets; set verified=false if snippets are empty.
Reply with ONLY JSON: {"claims": [{"fact": str, "source": str}], "guardrails": [str], "verified": bool}"""

SCRIPT_SYSTEM = """You write 35-45 second vertical-video explainer scripts (9:16).
Rules:
- 8 to 11 short punchy sentences; total 110-120 words (count carefully).
- One idea per sentence. Structure: hook question, common belief, "But" turn,
  2-3 escalating consequences, one mechanism sentence, payoff that answers the hook.
- Plain spoken prose: no abbreviations, no numerals with units (write "a billion joules"),
  no stage directions, no markdown.
- Each sentence gets a short visual hint for the storyboard.
Reply with ONLY JSON: {"title": str, "sentences": [{"text": str, "hint": str}]}"""

STORYBOARD_SYSTEM = """You are an animation director producing a scene spec for a
deterministic vector renderer (9:16, virtual canvas 1080x1920). The renderer already
applies the house style automatically: bright saturated palette, thick dark ink
outlines, soft contact shadows, handheld camera drift with slow push-ins, vignette,
and synced captions. You compose the story; the renderer makes it look consistent.

## Canvas rules
- Keep focal content inside x 100..980 and y 220..1220.
- Captions are rendered automatically at y=1350 — never place key content below y=1230.

## Scene rules
- One scene per sentence. Tile the timeline exactly: first start=0, last end=total,
  no gaps, no overlaps; cut exactly on the given sentence starts.
- 2-6 seconds per scene. The last scene is the payoff — make it the most iconic.
- ONE focal element per scene (the largest thing); at most 3 elements total.
  If it feels busy, delete elements.
- Motion must match meaning: pulse=energy/heartbeat, flicker=electric/unstable,
  grow=growth/accumulation, spin=orbits/cycles, drift=calm, rise=escape/steam/smoke,
  shake=impact. Use "static" only for cards and labels.
- Background sets place and mood: space(cosmic/scale), sky or ground(outdoors/everyday),
  dusk(tension/danger), lab(explainer/tech), gradient(dramatic), flat(neutral).
- Use stick_figure when a human point of view helps; faces read best at size >= 260.
- Increase size/count across consecutive escalation scenes to build intensity.

## Text slots (renderer positions them; keep each under 34 characters)
- header: this scene's claim or label (top)
- subhead: the punchline or big number (below header)
- note: an aside (lower area)
- chip: a stat or tag (bottom)

## Element vocabulary
bolt          - jagged electric discharge; flickers by itself
stick_figure  - a person; y is the FEET position; params: {"pose": {...}}, {"face": {...}} optional
orb           - glowing sphere: planets, suns, energy balls, pupils of fate
rings         - concentric rings: targets, orbits, ripples; spins if motion=spin
bar           - filling progress bar (shares, fractions, "how much")
battery       - battery filling up (stored energy)
gauge         - dial sweeping to a value (rates, power, percentages)
grid          - pop-in tiles for "many X"; params: {"count": n}
blob          - organic rounded shape: landmasses, cells, abstract masses; params: {"rot": radians}
cloud         - puffy cloud (weather, steam, thoughts)
cross_section - underground layers; y is the SURFACE line; pairs with column/bolt
column        - vertical glowing energy beam with rising sparks
particles     - rising dots: sparks, steam, debris; params: {"count": n}
cone          - growing volcano/mountain with glowing vent
card          - text card; params: {"lines": ["...", "..."]}
chart         - growing bar chart; params: {"count": n} or {"values": [0..1, ...]}

## Output
Reply with ONLY JSON:
{"title": str, "total": float,
 "scenes": [{"type": "generic", "bg": str, "start": float, "end": float,
             "elements": [{"type": str, "x": float, "y": float, "size": float,
                           "color": str, "motion": str, "phase": float,
                           "label": str, "params": {}}],
             "header": str, "subhead": str, "chip": str, "note": str}],
 "whips": [float], "palette": {}}"""

AUDIO_SYSTEM = """You are a sound designer for cartoon explainers. Produce an audio spec.
Chords: tile the timeline with segments named Dm (tension), F, Bb, Gm, A, D (payoff).
Cue types and good uses: whoosh (0.20s before each whip cut), thunder (after strikes),
zap (electric), pop (icons), chime (reveals/glass), glock (sparkle), riser (into eruptions),
impact (big hits), heartbeat (tension). Place 8-20 cues at the given cut/strike times.
Keep gain 0.2-0.9. Reply with ONLY JSON:
{"chords": [{"start": f, "end": f, "name": "Dm"}], "cues": [{"type": str, "t": f, "gain": f, "pan": f}], "duck_depth": 0.55}"""

QA_SYSTEM = """You are a strict animation QA reviewer. You receive deterministic checks
and rendered still frames. List concrete visual problems (clipped text, overlapping
elements, unreadable labels, characters cut off). verdict="fix" only for real problems
a viewer would notice; minor nitpicks are "low" severity and verdict stays "pass".
Reply with ONLY JSON: {"verdict": "pass"|"fix", "summary": str,
"issues": [{"still": str, "severity": "low"|"medium"|"high", "note": str}]}"""


def input_json(payload: dict) -> str:
    return "INPUT_JSON:\n" + json.dumps(payload, ensure_ascii=False)


def facts_user(topic: str, snippets: list[dict]) -> str:
    return f"Topic: {topic}\n\nSearch snippets:\n" + "\n".join(
        f"- [{s.get('title', '')}] {s.get('body', '')} ({s.get('url', '')})" for s in snippets
    ) + "\n\n" + input_json({"topic": topic, "snippets": snippets})


def script_user(topic: str, facts: dict | None) -> str:
    return f"Topic: {topic}\n\nVerified facts to respect:\n" + "\n".join(
        f"- {c.get('fact', '')}" for c in ((facts or {}).get("claims") or [])
    ) + "\n\n" + input_json({"topic": topic, "facts": facts or {}})


def script_revise_user(topic: str, previous: dict, feedback: str, facts: dict | None) -> str:
    import json as _j
    return (f"Topic: {topic}\nYour previous script:\n{_j.dumps(previous, ensure_ascii=False)}\n\n"
            f"The human reviewer says:\n\"\"\"{feedback}\"\"\"\n"
            f"Rewrite the script applying this feedback (keep 110-120 words, 8-11 sentences).\n\n"
            + input_json({"topic": topic, "feedback": feedback, "facts": facts or {}}))


def storyboard_user(topic: str, sentences: list[dict], total: float, duration_note: str = "") -> str:
    payload = {"topic": topic, "sentences": sentences, "total": round(total, 3),
               "cuts": [round(s["t0"], 3) for s in sentences]}
    return (f"Topic: {topic}. {duration_note}\nSentences with exact times:\n" +
            "\n".join(f"{s['t0']:6.2f}-{s['t1']:6.2f}  {s['text']}" for s in sentences)
            + "\n\n" + input_json(payload))


def audio_user(sentences: list[dict], cuts: list[float], whips: list[float], total: float) -> str:
    return ("Scene cuts and whips:\n" + "\n".join(f"cut {c:6.2f}" for c in cuts)
            + "\nwhips: " + ", ".join(f"{w:.2f}" for w in whips)
            + "\n\n" + input_json({"sentences": sentences, "cuts": [round(c, 3) for c in cuts],
                                   "whips": [round(w, 3) for w in whips], "total": round(total, 3)}))


def qa_user(deterministic: dict, still_names: list[str], script_title: str) -> str:
    return (f"Script: {script_title}\nDeterministic checks:\n"
            + json.dumps(deterministic, ensure_ascii=False)
            + f"\n\nStill frames attached: {', '.join(still_names)}"
            + "\n\n" + input_json({"deterministic": deterministic, "stills": still_names}))

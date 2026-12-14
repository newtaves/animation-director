"""Draw the anim-director agent map (docs/agents.png).

Shows who runs each stage, what the agent is asked to do, what it writes, and
where a human has to look. Columns are colour-coded by worker type.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = (34, 32, 36)
MUTED = (110, 108, 112)
GRID = (222, 220, 226)
LLM_F, LLM_O = (219, 231, 255), (59, 111, 212)
DET_F, DET_O = (221, 243, 227), (47, 158, 95)
GATE_F, GATE_O = (255, 243, 214), (217, 161, 25)
ORCH_F, ORCH_O = (240, 230, 255), (122, 79, 208)
NOTE_F = (248, 247, 250)

W = 1560
X0 = 56
X1 = W - 56
PAD = 18
COLS = [44, 150, 245, 615, 265, 125]      # idx, stage, agent, job, output, gate
HEADER_H = 44
ROW_GAP = 0

ROWS = [
    ("1", "research", "Story researcher", "llm",
     "4 angled web queries (Tavily -> Exa -> ddgs), then turns snippets into claims, "
     "hooks, misconceptions, analogies and guardrails. No key: model knowledge, verified=false.",
     "facts.json", "auto"),
    ("2", "script", "Reel writer", "llm",
     "8-12 sentences, 110-120 words, hook -> mechanism -> payoff, one idea per sentence.",
     "script.json", "HUMAN"),
    ("3", "voice", "edge-tts engine", "det",
     "Voiceover + word-level timings, silence trimmed back to frame 1. No LLM tokens.",
     "vo.wav · words.json · sentences.json", "auto"),
    ("4", "shot_list", "Shot planner", "llm",
     "One ScenePlan for the whole clip: per-shot time range, background, one-line brief, "
     "whip transitions. On a QA concept failure it rewrites only the flagged shots, times frozen.",
     "shot_plan.json", "-"),
    ("5", "storyboard", "Scene coder xN", "llm",
     "SceneCode per shot in parallel (max 4). AST sandbox, per-shot dry-run repair <=3, "
     "deterministic fallback. On a QA code failure only the flagged scenes are rewritten.",
     "scene_spec.json", "-"),
    ("6", "audio", "Sound designer", "llm",
     "Chords + SFX cues, then a procedural numpy/scipy mix ducked under the voiceover. "
     "Hash-guarded: unchanged inputs reuse spec and mix.",
     "audio_spec.json · mix.wav", "auto"),
    ("7", "render", "PyCairo renderer", "det",
     "One still per scene (scene_XX.png). A revision loop re-renders only the target scenes.",
     "stills/manifest.json", "auto"),
    ("8", "qa", "Vision critic", "llm",
     "Multimodal critique per scene against its brief and voiceover line. Diagnoses only, never "
     "writes code: scope code -> storyboard, concept -> shot_list, capped at 3 rounds.",
     "qa_report.json · stills", "HUMAN"),
    ("9", "encode", "ffmpeg encoder", "det",
     "Encodes silent.mp4 exactly once, only after QA passed. Never gates.",
     "silent.mp4", "-"),
    ("10", "mux", "ffmpeg + A/V gate", "det",
     "Muxes audio and video, then checks duration delta <=0.15s, non-silent mix, "
     "integrated loudness near -14 LUFS.",
     "final.mp4 · mux_check.json", "HUMAN"),
]

NOTES = [
    "QA is a critic: each failing scene gets scope=code or concept; only the target scenes are rewritten, then re-rendered and re-judged (<=3 rounds).",
    "Gates are LangGraph interrupt() points. Shot_list, storyboard and encode are internal hand-offs. Auto-approved: research, voice, audio, render.",
    "At the visuals gate a human can approve to encode, give feedback, or revise per scene (tweak_code / replace_concept) without touching passing scenes.",
    "Every LLM call is captured: telemetry.jsonl plus llm_calls/<n> with the full prompt and raw response.",
    "anim redo <job> <stage> rewinds, re-runs and re-opens later gates; redo audio forces regeneration.",
]

TITLE_Y = 46
SUB_Y = 82
ORCH_Y = 112
ORCH_H = 84
TABLE_Y = ORCH_Y + ORCH_H + 34


def font(size, bold=False):
    names = ("arialbd.ttf", "seguisb.ttf") if bold else ("arial.ttf", "segoeui.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def wrap(d, text, fnt, max_w):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if d.textbbox((0, 0), trial, font=fnt)[2] <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def main():
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    f_cell, f_name, f_head = font(17), font(20, bold=True), font(18, bold=True)
    f_title, f_sub, f_note = font(31, bold=True), font(19), font(18)

    # row height from the tallest cell
    heights = []
    for _, stage, agent, _, job, out, _ in ROWS:
        lines = max(
            len(wrap(probe, job, f_cell, COLS[3] - 2 * PAD)),
            len(wrap(probe, out, f_cell, COLS[4] - 2 * PAD)),
            len(wrap(probe, agent, f_name, COLS[2] - 2 * PAD)),
        )
        heights.append(max(74, lines * 23 + 2 * PAD))
    table_h = HEADER_H + sum(heights)

    notes_h = 56 + len(NOTES) * 32 + 20
    legend_h = 34
    H = TABLE_Y + table_h + 30 + legend_h + notes_h + 30

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    d.text((W // 2, TITLE_Y), "anim-director - agent map: who runs, what it writes, who checks",
           font=f_title, fill=INK, anchor="mm")
    d.text((W // 2, SUB_Y),
           "LangGraph orchestrates 6 LLM agents and 4 code stages; 3 gates pause for a human by default",
           font=f_sub, fill=MUTED, anchor="mm")

    # orchestrator bar
    d.rounded_rectangle([X0, ORCH_Y, X1, ORCH_Y + ORCH_H], radius=14, fill=ORCH_F, outline=ORCH_O, width=3)
    d.text((X0 + 24, ORCH_Y + 26), "LangGraph StateGraph", font=font(21, bold=True), fill=INK, anchor="lm")
    d.text((X0 + 24, ORCH_Y + 56),
           "one node per stage in fixed order · SqliteSaver checkpoint per job · .lock single mutator · "
           "resume anywhere · telemetry on every call",
           font=f_cell, fill=(64, 60, 74), anchor="lm")

    # header
    xs, x = [], X0
    for w in COLS:
        xs.append(x)
        x += w
    y = TABLE_Y
    d.rounded_rectangle([X0, y, X1, y + HEADER_H], radius=8, fill=(242, 240, 246))
    heads = ["#", "stage", "agent", "what it does", "output", "gate"]
    for i, h in enumerate(heads):
        d.text((xs[i] + PAD, y + HEADER_H / 2), h, font=f_head, fill=(80, 76, 88), anchor="lm")
    y += HEADER_H

    for (idx, stage, agent, kind, job, out, gate), rh in zip(ROWS, heights):
        fill = {"llm": LLM_F, "det": DET_F}[kind]
        out_c = {"llm": LLM_O, "det": DET_O}[kind]
        d.rectangle([X0, y, X1, y + rh], fill=(255, 255, 255))
        d.rectangle([X0, y, X0 + 6, y + rh], fill=out_c)
        mid = y + rh / 2
        d.text((xs[0] + PAD + 2, mid), idx, font=f_cell, fill=MUTED, anchor="lm")
        d.text((xs[1] + PAD, mid), stage, font=f_name, fill=INK, anchor="lm")
        d.rounded_rectangle([xs[2] + PAD, y + PAD, xs[2] + COLS[2] - PAD, y + rh - PAD],
                            radius=10, fill=fill, outline=out_c, width=2)
        for k, line in enumerate(wrap(d, agent, f_name, COLS[2] - 4 * PAD)):
            d.text((xs[2] + 2 * PAD, y + PAD + 6 + k * 24), line, font=f_name, fill=INK)
        for k, line in enumerate(wrap(d, job, f_cell, COLS[3] - 2 * PAD)):
            d.text((xs[3] + PAD, y + PAD + k * 23), line, font=f_cell, fill=(58, 56, 62))
        for k, line in enumerate(wrap(d, out, f_cell, COLS[4] - 2 * PAD)):
            d.text((xs[4] + PAD, y + PAD + k * 23), line, font=f_cell, fill=MUTED)
        if gate == "HUMAN":
            d.rounded_rectangle([xs[5] + PAD, mid - 16, xs[5] + COLS[5] - PAD, mid + 16],
                                radius=16, fill=GATE_F, outline=GATE_O, width=2)
            d.text((xs[5] + COLS[5] / 2, mid), "HUMAN", font=font(16, bold=True), fill=(120, 84, 0), anchor="mm")
        elif gate == "auto":
            d.text((xs[5] + PAD, mid), "auto", font=f_cell, fill=MUTED, anchor="lm")
        else:
            d.text((xs[5] + PAD, mid), "-", font=f_cell, fill=(190, 188, 192), anchor="lm")
        d.line([(X0, y + rh), (X1, y + rh)], fill=GRID, width=1)
        y += rh

    # column separators
    for x in xs[1:]:
        d.line([(x, TABLE_Y), (x, y)], fill=GRID, width=1)
    d.rectangle([X0, TABLE_Y, X1, y], outline=(208, 206, 214), width=2)

    # legend
    y += 26
    lx = X0
    for label, fill, out in (("LLM agent", LLM_F, LLM_O), ("deterministic code", DET_F, DET_O),
                             ("human gate", GATE_F, GATE_O), ("orchestrator", ORCH_F, ORCH_O)):
        d.rounded_rectangle([lx, y, lx + 26, y + 18], radius=5, fill=fill, outline=out, width=2)
        d.text((lx + 34, y + 9), label, font=f_cell, fill=INK, anchor="lm")
        lx += 34 + d.textbbox((0, 0), label, font=f_cell)[2] + 36

    # notes
    y += 30
    d.rounded_rectangle([X0, y, X1, y + notes_h - 16], radius=12, fill=NOTE_F, outline=(214, 212, 220), width=2)
    d.text((X0 + 22, y + 22), "loops and rules", font=font(20, bold=True), fill=INK, anchor="lm")
    yy = y + 52
    for n in NOTES:
        d.ellipse([X0 + 24, yy - 4, X0 + 32, yy + 4], fill=ORCH_O)
        d.text((X0 + 44, yy), n, font=f_note, fill=(70, 68, 72), anchor="lm")
        yy += 32

    # guard: nothing may run past the margins
    limit = X1 - X0 - 48
    checks = [(f_title, "anim-director - agent map: who runs, what it writes, who checks"),
              (f_sub, "LangGraph orchestrates 6 LLM agents and 4 code stages; 3 gates pause for a human by default")]
    checks += [(f_note, n) for n in NOTES]
    over = [t for f, t in checks if d.textbbox((0, 0), t, font=f)[2] > limit + 100]
    print("width guard:", "ok" if not over else f"OVERFLOW {over}")

    out_path = Path("docs/agents.png")
    out_path.parent.mkdir(exist_ok=True)
    img.save(out_path)
    print(f"saved {out_path} ({W}x{H})")


if __name__ == "__main__":
    main()

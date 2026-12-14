"""Draw the anim-director workflow as a flowchart PNG (docs/workflow.png)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = (34, 32, 36)
LLM_F, LLM_O = (219, 231, 255), (59, 111, 212)
DET_F, DET_O = (221, 243, 227), (47, 158, 95)
GATE_F, GATE_O = (255, 243, 214), (217, 161, 25)
AUTO_F, AUTO_O = (250, 250, 244), (190, 170, 110)
DONE_F, DONE_O = (240, 230, 255), (122, 79, 208)
LOOP = (200, 60, 60)
FEED = (120, 120, 132)
MUTED = (110, 108, 112)

W = 1240
BOX_X0, BOX_X1 = 430, 810
CX = (BOX_X0 + BOX_X1) // 2
LOOP_FEEDBACK_X = 370
LOOP_QA_X = 300
RIGHT_X = 880

NODES = [
    ("start", 'anim new "topic"', "or anim web -> New job", "start", None),
    ("bootstrap", "bootstrap", "job dir + LangGraph checkpoint + lock", "det", None),
    ("research", "research", "web search x4 -> LLM story researcher", "llm", "facts.json"),
    ("g_research", "review: research", "auto-approved by default", "auto", None),
    ("script", "script", "LLM writer -> 110-120 word reel", "llm", "script.json"),
    ("g_script", "review: script", "always-on human gate", "gate", None),
    ("voice", "voice", "edge-tts -> voiceover + word timings", "det", "vo.wav . words.json"),
    ("g_voice", "review: voice", "auto-approved by default", "auto", None),
    ("shot_list", "shot_list", "LLM plans shots: bg + brief + whips (no gate)", "llm", "shot_plan.json"),
    ("storyboard", "storyboard", "per-scene code, parallel, self-dry-run (no gate)", "llm", "scene_spec.json"),
    ("audio", "audio", "LLM chords + cues -> procedural mix", "llm", "audio_spec.json . mix.wav"),
    ("g_audio", "review: audio", "auto-approved by default (reused if unchanged)", "auto", None),
    ("render", "render", "one still per scene, only targets re-rendered", "det", "stills/scene_XX.png"),
    ("g_render", "review: render", "auto-approved by default", "auto", None),
    ("qa", "qa", "vision critic: judges stills, diagnoses only", "llm", "qa_report.json"),
    ("g_qa", "review: visuals", "stills gallery + per-scene revise (code / concept)", "gate", None),
    ("encode", "encode", "video encoded exactly once, after QA", "det", "silent.mp4"),
    ("mux", "mux", "ffmpeg + A/V gate: sync, silence, LUFS", "det", "final.mp4 . mux_check.json"),
    ("g_mux", "review: final", "always-on human gate", "gate", None),
    ("done", "DONE", "collect artifacts/final.mp4", "done", None),
]

STAGE_H, GATE_H, PILL_H = 96, 50, 54
GAP = 38
TITLE_Y = 42
LEGEND_Y = 118
TOP_Y = 180


def font(size, bold=False):
    for name in (("arialbd.ttf", "seguisb.ttf") if bold else ("arial.ttf", "segoeui.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def wrap(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textbbox((0, 0), t, font=fnt)[2] <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def measure():
    h = TOP_Y
    for _, _, _, kind, _ in NODES:
        h += (STAGE_H if kind in ("llm", "det") else GATE_H if kind in ("gate", "auto") else PILL_H) + GAP
    return h + 210  # cross-cutting box + margin


def arrow(d, x, y0, y1, col=INK, w=3):
    d.line([(x, y0), (x, y1 - 10)], fill=col, width=w)
    d.polygon([(x - 7, y1 - 12), (x + 7, y1 - 12), (x, y1)], fill=col)


def elbow(d, pts, col, w=3, head=True):
    for a, b in zip(pts, pts[1:]):
        d.line([a, b], fill=col, width=w)
    if head:
        (x, y), (px, _) = pts[-1], pts[-2]
        dx = 1 if x > px else -1
        d.polygon([(x - 7 * dx, y - 6), (x - 7 * dx, y + 6), (x + 4 * dx, y)], fill=col)


def draw_box(d, y, kind, title, sub):
    h = STAGE_H if kind in ("llm", "det") else GATE_H if kind in ("gate", "auto") else PILL_H
    fill, out = {"llm": (LLM_F, LLM_O), "det": (DET_F, DET_O),
                 "gate": (GATE_F, GATE_O), "auto": (AUTO_F, AUTO_O),
                 "start": (DONE_F, DONE_O), "done": (DONE_F, DONE_O)}[kind]
    if kind in ("gate", "auto", "start", "done"):
        d.rounded_rectangle([BOX_X0 + 40, y, BOX_X1 - 40, y + h], radius=h // 2,
                            fill=fill, outline=out, width=3)
    else:
        d.rounded_rectangle([BOX_X0, y, BOX_X1, y + h], radius=14,
                            fill=fill, outline=out, width=3)
    f_t, f_s = font(25, bold=True), font(19)
    d.text((CX, y + h / 2 - (14 if sub else 8)), title, font=f_t, fill=INK, anchor="mm")
    if sub:
        d.text((CX, y + h / 2 + 16), sub, font=f_s, fill=(70, 68, 72), anchor="mm")
    return y, y + h


def main():
    H = measure()
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    d.text((W // 2, TITLE_Y), "anim-director - LangGraph workflow with human-in-the-loop gates",
           font=font(30, bold=True), fill=INK, anchor="mm")

    lx = 60
    for label, fill, out in (("LLM step", LLM_F, LLM_O), ("deterministic", DET_F, DET_O),
                             ("human review gate", GATE_F, GATE_O),
                             ("auto-approved by default", AUTO_F, AUTO_O)):
        d.rounded_rectangle([lx, LEGEND_Y, lx + 26, LEGEND_Y + 18], radius=5,
                            fill=fill, outline=out, width=2)
        d.text((lx + 34, LEGEND_Y + 9), label, font=font(17), fill=INK, anchor="lm")
        lx += 34 + d.textbbox((0, 0), label, font=font(17))[2] + 34

    y = TOP_Y
    centers = {}
    for nid, title, sub, kind, artifact in NODES:
        y0, y1 = draw_box(d, y, kind, title, sub)
        centers[nid] = (y0, y1)
        if artifact:
            ty = y0 + (y1 - y0) / 2
            for i in range(4):
                d.line([(BOX_X1 + 8, ty), (RIGHT_X - 10, ty)], fill=(180, 178, 182), width=2)
            d.text((RIGHT_X, ty), artifact, font=font(19), fill=MUTED, anchor="lm")
        nxt = NODES[NODES.index((nid, title, sub, kind, artifact)) + 1][0] if nid != "done" else None
        if nxt:
            arrow(d, CX, y1 + 2, centers_next_top(y, kind, artifact))
        y = y1 + GAP
    _ = nxt

    def ntop(nid):
        return centers[nid][0]

    # rebuild arrows with known centers (second pass over gaps)
    # (arrows already drawn sequentially; loops below use final centers)

    # feedback loop: script gate -> script stage
    y_gate = (centers["g_script"][0] + centers["g_script"][1]) / 2
    y_stage = (centers["script"][0] + centers["script"][1]) / 2
    elbow(d, [(BOX_X0 + 40, y_gate + 18), (LOOP_FEEDBACK_X, y_gate + 18),
              (LOOP_FEEDBACK_X, y_stage), (BOX_X0 - 4, y_stage)], FEED, w=3)
    d.text((LOOP_FEEDBACK_X - 10, (y_gate + y_stage) / 2), "feedback -> revise",
           font=font(17), fill=FEED, anchor="rm")

    # vision QA revision loop: qa -> shot_list (concept) or storyboard (code)
    y_qa = (centers["qa"][0] + centers["qa"][1]) / 2
    y_sl = (centers["shot_list"][0] + centers["shot_list"][1]) / 2
    elbow(d, [(BOX_X0 + 40, y_qa + 20), (LOOP_QA_X, y_qa + 20),
              (LOOP_QA_X, y_sl), (BOX_X0 - 4, y_sl)], LOOP, w=4)
    d.text((LOOP_QA_X - 12, (y_qa + y_sl) / 2),
           "verdict: fix ->\nconcept: shot_list\ncode: storyboard\n(target scenes only,\naudio reused)",
           font=font(17), fill=LOOP, anchor="rm")

    # storyboard dry-run self-repair (right side mini loop)
    y_sb_t = centers["storyboard"][0]
    elbow(d, [(BOX_X1 - 60, y_sb_t), (BOX_X1 - 60, y_sb_t - 22), (BOX_X1 + 26, y_sb_t - 22),
              (BOX_X1 + 26, y_sb_t - 2)], LLM_O, w=3)
    d.text((BOX_X1 + 30, y_sb_t - 40), "a scene fails dry-run ->\nonly that scene re-rolls (<=3)",
           font=font(17), fill=LLM_O, anchor="lm")

    # cross-cutting box
    y += 24
    d.rounded_rectangle([60, y, W - 60, H - 34], radius=14, fill=(248, 247, 250),
                        outline=(210, 208, 214), width=2)
    d.text((84, y + 22), "cross-cutting", font=font(21, bold=True), fill=INK, anchor="lm")
    notes = [
        "LangGraph SqliteSaver checkpoint + per-job lock - crash-safe resume, auto-heal after a crash",
        "telemetry.jsonl + llm_calls/ - stage timings, LLM usage, tokens, est. cost, raw responses",
        "gates: script / visuals / final always pause - others via ANIM_AUTO_APPROVE or --auto",
        "QA never writes code: it diagnoses per scene, the owning stage rewrites only the target scenes",
        "mux A/V gate before the final review: duration sync <0.15s, non-silent audio, -14 LUFS report",
    ]
    yy = y + 56
    for n in notes:
        d.ellipse([84, yy - 4, 92, yy + 4], fill=LLM_O)
        d.text((104, yy), n, font=font(18), fill=(70, 68, 72), anchor="lm")
        yy += 34

    out = Path("docs/workflow.png")
    out.parent.mkdir(exist_ok=True)
    img.save(out)
    print(f"saved {out} ({W}x{H})")


def centers_next_top(y, kind, artifact):
    h = STAGE_H if kind in ("llm", "det") else GATE_H if kind in ("gate", "auto") else PILL_H
    return y + h + GAP - 4


if __name__ == "__main__":
    main()

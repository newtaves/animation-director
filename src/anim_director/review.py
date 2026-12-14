"""Review payloads shown to the human at each gate (CLI and web render these)."""
from pathlib import Path

STAGE_ARTIFACTS = {
    "research": [("facts", "json")],
    "script": [("script", "json")],
    "voice": [("vo", "audio"), ("words", "json"), ("sentences", "json")],
    "storyboard": [("scene_spec", "json")],
    "audio": [("audio_spec", "json"), ("mix", "audio")],
    "render": [("stills", "images"), ("silent", "video")],
    "qa": [("qa_report", "json")],
    "mux": [("final", "video")],
}

STAGE_TITLES = {
    "research": "Research — story material for the writer",
    "script": "Script — narration text",
    "voice": "Voiceover — audio + word timings",
    "storyboard": "Storyboard — scene spec",
    "audio": "Sound — music + SFX cues",
    "render": "Render — stills + silent video",
    "qa": "QA — visual check report",
    "mux": "Final — deliverable MP4",
}


def _preview_facts(state) -> str:
    f = state.get("facts") or {}
    lines = []
    if not f.get("verified", False):
        lines.append("verified: FALSE — claims ungrounded, treat as raw material only")
    for c in f.get("claims", []):
        lines.append(f"• {c.get('fact', '')}  [{c.get('source', '')[:40]}]")
    if f.get("hooks"):
        lines.append("opening angles: " + " | ".join(f["hooks"][:3]))
    if f.get("misconceptions"):
        lines.append("myths to bust: " + " | ".join(f["misconceptions"][:3]))
    if f.get("analogies"):
        lines.append("analogies: " + " | ".join(f["analogies"][:3]))
    if f.get("guardrails"):
        lines.append("guardrails: " + " | ".join(f["guardrails"][:3]))
    return "\n".join(lines)


def _preview_script(state) -> str:
    s = state.get("script") or {}
    out = [f"title: {s.get('title', '')}   words: {sum(len(x['text'].split()) for x in s.get('sentences', []))}"]
    for i, sent in enumerate(s.get("sentences", [])):
        out.append(f"{i:>2}. {sent['text']}   [{sent.get('hint', '')}]")
    return "\n".join(out)


def _preview_voice(state) -> str:
    t = state.get("timings") or {}
    out = [f"duration: {t.get('duration', 0):.2f}s (+tail)   words: {len(t.get('words', []))}"]
    for s in t.get("sentences", []):
        out.append(f"{s['t0']:6.2f}-{s['t1']:6.2f}  {s['text']}")
    return "\n".join(out)


def _preview_storyboard(state) -> str:
    sp = state.get("scene_spec") or {}
    out = [f"total: {sp.get('total', 0):.2f}s   scenes: {len(sp.get('scenes', []))}   whips: {sp.get('whips', [])}"]
    for sc in sp.get("scenes", []):
        if sc.get("type") == "generic":
            els = ", ".join(e.get("type", "?") for e in sc.get("elements", []))
            out.append(f"{sc['start']:6.2f}-{sc['end']:6.2f}  generic[{sc.get('bg', 'flat')}]  {els}")
            if sc.get("header"):
                out.append(f"            header: {sc['header']}")
        else:
            key_params = {k: v for k, v in (sc.get("params") or {}).items()
                          if k in ("title", "label", "header", "chip", "kicker", "tag", "note", "lines")}
            out.append(f"{sc['start']:6.2f}-{sc['end']:6.2f}  {sc['type']:<16} {key_params}")
    return "\n".join(out)


def _preview_audio(state) -> str:
    import json as _j
    a = state.get("audio_spec")
    if not a:
        p = (state.get("artifacts") or {}).get("audio_spec")
        a = _j.loads(Path(p["path"]).read_text(encoding="utf-8")) if p else {}
    chords = a.get("chords", [])
    cues = a.get("cues", [])
    out = [f"chords: " + ", ".join(f"{c['name']} {c['start']:.1f}-{c['end']:.1f}" for c in chords)]
    for c in cues:
        out.append(f"  {c['t']:6.2f}  {c['type']:<9} gain={c.get('gain', 0.5):.2f} pan={c.get('pan', 0):+.1f}")
    return "\n".join(out[:24]) + (f"\n  … +{len(cues) - 24} more" if len(cues) > 24 else "")


def _preview_render(state, store, job_id) -> str:
    arts = state.get("artifacts") or {}
    lines = []
    if "stills" in arts:
        import json as _j
        m = _j.loads(Path(arts["stills"]["path"]).read_text())
        lines.append(f"stills: {', '.join(m['files'])}")
    if "silent" in arts:
        lines.append(f"silent video: {arts['silent']['path']}")
    return "\n".join(lines)


def _preview_qa(state) -> str:
    q = state.get("qa_report") or {}
    out = [f"verdict: {q.get('verdict')} — {q.get('summary', '')}"]
    for i in q.get("issues", [])[:12]:
        out.append(f"• [{i.get('severity', '?')}] {i.get('still', '')}: {i.get('note', '')}")
    return "\n".join(out)


def _preview_final(state) -> str:
    arts = state.get("artifacts") or {}
    e = arts.get("final") or {}
    return f"deliverable: {e.get('path', '?')}"


def build_payload(stage: str, state: dict, store, job_id: str) -> dict:
    prev = None
    arts = (state.get("artifacts") or {})
    entry = arts.get(STAGE_ARTIFACTS[stage][0][0])
    if entry and entry.get("revision", 1) > 1:
        sidecar = Path(entry["path"]).parent / f"_prev_{STAGE_ARTIFACTS[stage][0][0]}_{entry['revision'] - 1}.json"
        if sidecar.exists():
            try:
                prev = sidecar.read_text(encoding="utf-8")[:4000]
            except OSError:
                prev = None
    preview = {
        "research": _preview_facts, "script": _preview_script, "voice": _preview_voice,
        "storyboard": _preview_storyboard, "audio": _preview_audio,
        "render": lambda s: _preview_render(s, store, job_id), "qa": _preview_qa,
        "mux": _preview_final,
    }[stage](state)
    return {
        "stage": stage,
        "title": STAGE_TITLES[stage],
        "revision": entry.get("revision", 0) if entry else 0,
        "feedback_note": state.get("feedback") or (state.get("last_feedback") or {}).get(stage),
        "artifacts": [{"name": n, "kind": k, "path": str(arts[n]["path"])}
                      for n, k in STAGE_ARTIFACTS[stage] if n in arts],
        "preview": preview,
        "previous": prev,
        "options": ["approve", "feedback", "manual"] + (["skip"] if stage in ("research", "qa") else []),
    }

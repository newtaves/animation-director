# anim-director

LangGraph pipeline that turns a topic into a finished vertical animated short
(9:16, narration, procedural soundtrack, PyCairo vector animation) with an
**LLM at every creative step** (Fireworks AI) and a **human review gate after
every stage** — from the CLI or a built-in review web app.

```
research ──► script ──► voice ──► storyboard ──► audio ──► render ──► qa ──► mux
   │           │          │           │            │          │         │      │
   └────────────── human review gate after each stage ─────────────────────────┘
```

- **LLM (Fireworks AI)** writes: fact sheet, script, scene spec, audio spec, QA triage.
  All outputs are validated pydantic schemas; invalid JSON is retried with the error.
- **Deterministic engine** does everything else: edge-tts + word timings, numpy/scipy
  soundtrack, PyCairo renderer, ffmpeg mux. Same spec = same video.
- **QA auto-fix loop**: OCR + pixel checks on rendered stills; found issues are sent back
  to the storyboard stage as bounded revision requests before the human ever sees them.
- **Human-in-the-loop**: at each gate you can *approve*, *give feedback* (LLM revises),
  or *edit the artifact manually* (file or in-browser editor) — your edits are re-ingested
  as-is on resume.
- **Resumable**: every job is a LangGraph thread persisted in SQLite. Any CLI/web
  invocation resumes exactly where it paused.

## Setup

```sh
cd anim-director
uv sync                 # creates .venv + uv.lock (self-contained)
# .env (already present if copied):
#   FIREWORKS_API_KEY=...
#   FIREWORKS_MODEL=accounts/fireworks/models/glm-5p3-flash
uv run anim doctor      # verify ffmpeg, deps, api key, reachability
```

## CLI

```sh
uv run anim new "what would happen if all the lightning struck one spot" [--tiny]
uv run anim status                # all jobs
uv run anim status <job_id>       # per-stage status
uv run anim resume <job_id>       # interactive gate review
uv run anim approve <job_id>      # approve pending stage (non-interactive)
uv run anim feedback <job_id> "make the hook punchier"
uv run anim edit <job_id> scene_spec   # open artifact in $EDITOR, then resume
uv run anim still <job_id> 7.2    # preview frame at t=7.2s
uv run anim skip <job_id>         # skip pending stage (research/qa only)
uv run anim web [--port 8765]     # start the review web app
uv run anim doctor
```

## Web review app

`uv run anim web` → http://127.0.0.1:8765

- Ctrl+C shuts down cleanly within ~5s even with browser tabs open
  (open media/poll connections would otherwise block the drain forever on Windows).

- dashboard: all jobs, stage, status
- job page: stage table, artifact links, and when a gate is pending:
  - **Approve & continue**
  - **Ask LLM to revise** (feedback box)
  - **Edit artifact** (JSON validated in-browser save; changes are used as-is)
  - audio/video players, stills gallery, final MP4 download
- the page polls while the graph runs in a background thread

CLI `approve`/`feedback` commands mutate the same job state; a per-job lock file
prevents two mutators at once.

## Review gate options

| Action | Effect |
|---|---|
| approve | stage marked approved, pipeline advances |
| feedback "…" | same stage re-runs with your text (max `max_revisions`, default 3) |
| manual edit | change the artifact file (editor or web), resume: node re-ingests from disk without calling the LLM |
| skip | only for `research` and `qa` (other stages fall back to approve) |

## Rewinding (redo from any stage)

You are not locked into forward motion — rewind to any stage that has run, change
something, and every later stage re-runs and re-opens its review gate:

```sh
uv run anim redo <job_id>                      # interactive: lists stages, pick one
uv run anim redo <job_id> script -f "punchier hook"
```

- stages **before** the rewind target are skipped as-is (no LLM/TTS cost, artifacts kept)
- the target stage re-runs (with your feedback, if given)
- every later gate re-opens so you re-review down to the final MP4
- works on finished jobs too (e.g. redo `mux` to re-export)

In the web app each stage row has a **redo ↺** button, plus a "Rewind to a stage"
card with an optional feedback note.

## Job layout

```
jobs/<job_id>/
├── checkpoints.sqlite    # LangGraph checkpointer (resume state)
├── state.json            # human-readable mirror + pending review payload
├── .lock                 # single-mutator lock
└── artifacts/
    ├── facts.json  script.json
    ├── audio/ vo.wav vo_raw.mp3 words_new.json sentences.json
    ├── scene_spec.json  audio_spec.json  qa_report.json
    ├── mix.wav  stills/  silent.mp4  final.mp4
```

## Architecture

```
src/anim_director/
├── cli.py          typer app (new/resume/approve/feedback/edit/still/web/status/doctor)
├── webapp.py       FastAPI review UI (Jinja2 + htmx, no node build)
├── graph.py        StateGraph: 8 stage nodes + interrupt-based review gates
├── runner.py       invoke/persist/resume; interactive gate loop
├── llm.py          ChatFireworks wrapper: structured output + retry + fake map
├── prompts.py      all prompts (each ends with an INPUT_JSON block)
├── nodes/
│   ├── schemas.py  FactsSpec, ScriptSpec, SceneSpec-in-catalog, AudioSpec, QaReport
│   └── stages.py   research | script | voice | storyboard | audio | render | qa | mux
├── engine/
│   ├── tts.py timing.py     edge-tts + silence trim + word timings
│   ├── synth.py             audio_spec -> mix.wav (numpy/scipy)
│   ├── catalog.py           scene spec validation/normalization
│   ├── renderer.py          PyCairo builders (virtual 1080x1920, resolution-independent)
│   ├── qa.py                OCR + pixel sanity checks
│   └── mux.py               loudness-normalized final mux
├── review.py         gate payload builder (previews, artifacts, options)
├── store.py          registry, artifact hashing, per-job lock
└── state.py          JobState channels
```

## Tests

```sh
uv run pytest            # 34 tests, offline (fake LLM + fake TTS)
```

- every engine module has unit tests (timing invariants, synth bounds, catalog
  validation, deterministic rendering, OCR QA)
- one end-to-end graph test drives a full tiny job through all 8 gates
- HITL flows tested: feedback revision loop, manual edit re-ingestion, skip
  fallback, resume from a "fresh process", web feedback/approve to finish
- real-service checks are opt-in (`FIREWORKS_API_KEY` present) or run live:
  `uv run python scripts\e2e_fake.py` for a fast offline e2e

## Tiny mode & real runs

`--tiny` renders 270x480 @ 12fps with the real LLM/TTS — a full video in about a
minute. Drop the flag for the 1080x1920 @ 30fps deliverable (the render stage is
the slow part). The finished sample job `jobs/a01a8b828f` was produced with the
real Fireworks model in tiny mode, including a QA auto-fix loop and a human
feedback revision.

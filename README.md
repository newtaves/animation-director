# anim-director

LangGraph pipeline that turns a topic into a finished vertical animated short
(9:16, narration, procedural soundtrack, PyCairo vector animation) with an
**LLM at every creative step** (Fireworks AI) and a **human review gate after
every stage** — from the CLI or a built-in review web app.

```
research ──► script ──► voice ──► shot_list ──► storyboard ──► audio ──► render ──► qa ──► encode ──► mux
   └───────────────┬─────────────┘       │            │            │         │        │        │       │
   auto by default │ (gates: script, visuals, final always pause)    │        │        │       │
                   └── feedback / edit / skip at any gate ────────────┘        │        │       │
                                 per-scene dry-run self-repair ────────────────┘        │       │
                                 QA: diagnose only, owners rewrite targets ────────────┘       │
```

- **LLM (Fireworks AI)** writes: fact sheet, script, shot plan, per-scene drawing code
  (parallel, one call per scene), audio spec. All outputs are validated pydantic schemas;
  invalid JSON is retried with the error.
- **Deterministic engine** does everything else: edge-tts + word timings, numpy/scipy
  soundtrack, PyCairo renderer, ffmpeg mux + A/V gate. Same spec = same video.
- **Self-healing, per scene**: each scene's `draw()` is generated, sandbox-validated and
  dry-run independently — a broken scene re-rolls only itself (≤3).
- **Encode once**: one still per scene renders first, the vision critic judges them, and
  `silent.mp4` is encoded exactly once after QA passes.
- **QA is a judge, not a coder**: a multimodal critic looks at one still per scene with
  its brief and voiceover line. Each failure carries a scope — `code` (wrong drawing) or
  `concept` (wrong idea). The storyboard rewrites the code of `code` scenes; the shot
  planner replaces the brief of `concept` scenes, then only those scenes are re-rendered
  and re-judged (≤3 rounds, then a human decides). QA never edits code, OCR or pixels.
- **Targeted revisions at the gate**: at the visuals gate you can approve to encode, or
  send per-scene edits (`tweak_code` / `replace_concept`); passing scenes keep their code.
- **A/V gate before the final review**: `mux_check.json` verifies |video−audio| < 0.15s,
  refuses silent exports, and reports integrated loudness (LUFS, −14 target).
- **Human-in-the-loop**: at each gate you can *approve*, *give feedback* (LLM revises),
  or *edit the artifact manually* (file or in-browser editor) — your edits are re-ingested
  as-is on resume. By default 3 gates pause (script, visuals, final); the rest
  auto-approve (see `--auto`). Shot code is never reviewed as text: you judge stills.
- **Resumable**: every job is a LangGraph thread persisted in SQLite. Any CLI/web
  invocation resumes exactly where it paused.

## Setup

```sh
cd anim-director
uv sync                 # creates .venv + uv.lock (self-contained)
# .env (already present if copied):
#   FIREWORKS_API_KEY=...
#   FIREWORKS_MODEL=accounts/fireworks/models/glm-5p3-flash
#   TAVILY_API_KEY=tvly-...     # web research (preferred)
#   EXA_API_KEY=...             # search backup (used if Tavily fails)
uv run anim doctor      # verify ffmpeg, deps, api keys, reachability
```

## Research (web search)

The research stage runs four angled queries per topic (surprising facts, myths,
mechanism, size comparisons) and feeds the snippets to the story researcher. Providers
are used in order:

1. **Tavily** — preferred; LLM-ready snippets, one call per angle.
2. **Exa** — automatic backup when Tavily fails or returns nothing.
3. **ddgs** — keyless scraping, last resort (free but can be throttled).

Keys live in `anim-director/.env` or the environment. With no keys the stage still
runs: the researcher falls back to well-established model knowledge, sets
`verified=false`, and marks every claim `"model knowledge (unverified)"` — it never
returns an empty fact sheet just because search failed. `ANIM_SEARCH_OFFLINE=1` skips
search entirely (the test suite sets it). Every query is logged as a `search` event in
telemetry, including provider, result count, and errors.

## CLI

```sh
uv run anim new "what would happen if all the lightning struck one spot" [--tiny] [--auto all]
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

## Gate policy (auto-approve)

By default these gates **auto-approve**: `research`, `voice`, `audio`, `render` — the
human pauses are `script`, `qa`/visuals, and `final`. Unchanged audio is reused (never
re-asked) when a visual-only fix re-runs the storyboard. Visual feedback first appears
at the `qa` gate, where the stills exist.

Override per job with `--auto all` (fully unattended), `--auto none` (every stage pauses),
or a comma list, e.g. `--auto research,voice`. A run that ends with `--auto all` still
records an `auto` decision per gate in telemetry. `shot_list` (visual plan), `storyboard`
(scene code) and `encode` (video encoding) are internal hand-offs and never have a gate.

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
| revise (qa only) | per-scene edits: `tweak_code` (storyboard) or `replace_concept` (shot_list); only listed scenes change |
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
├── telemetry.jsonl       # per-event log: stages, gates, decisions, LLM calls
├── llm_calls/            # FULL prompt + raw response of every LLM call
└── artifacts/
    ├── facts.json  script.json
    ├── audio/ vo.wav vo_raw.mp3 words_new.json sentences.json
    ├── shot_plan.json  scene_spec.json
    ├── stills/ (scene_XX.png + manifest.json, one still per scene)
    ├── audio_spec.json  mix.wav  qa_report.json
    ├── silent.mp4  mux_check.json  final.mp4
```

## Telemetry

Every job logs stage timings, gates, decisions, artifact writes, errors — and every
LLM round-trip (schema, stage, model, duration, token usage, ok/error) — to
`jobs/<id>/telemetry.jsonl`, with the full prompt + raw response of each call in
`jobs/<id>/llm_calls/`.

```sh
uv run anim telemetry <job_id>            # stage-time table + token totals
uv run anim telemetry <job_id> --calls 5  # table of the last 5 LLM calls
uv run anim telemetry <job_id> --tail 20  # dump raw events
```

or open `/jobs/<id>/telemetry` in the web app (linked from the job page). Cost
estimates appear once you provide your Fireworks rates ($ per 1M tokens, env vars):

```sh
set PRICE_INPUT_PER_M=0.20
set PRICE_OUTPUT_PER_M=0.80
```

## Architecture

![workflow](docs/workflow.png) — regenerate with `uv run python scripts/draw_workflow.py`

![agent map](docs/agents.png) — who runs each stage, what it writes, where a human checks; regenerate with `uv run python scripts/draw_agents.py`

```
src/anim_director/
├── cli.py          typer app (new/resume/approve/feedback/edit/still/web/status/telemetry/doctor)
├── webapp.py       FastAPI review UI (Jinja2 + htmx, no node build)
├── graph.py        StateGraph: 10 stage nodes + interrupt-based review gates + auto-approve
├── runner.py       invoke/persist/resume; interactive gate loop
├── llm.py          ChatFireworks wrapper: structured output + retry + fake map
├── prompts.py      all prompts (each ends with an INPUT_JSON block)
├── nodes/
│   ├── schemas.py  FactsSpec, ScriptSpec, ScenePlan, SceneCode, AudioSpec, QaReport
│   └── stages.py   research | script | voice | shot_list | storyboard | audio |
│                   render | qa | encode | mux
├── engine/
│   ├── tts.py timing.py     edge-tts + silence trim + word timings
│   ├── synth.py             audio_spec -> mix.wav (numpy/scipy)
│   ├── catalog.py           scene spec validation/normalization
│   ├── renderer.py          PyCairo builders (virtual 1080x1920, resolution-independent)
│   ├── qa.py                vision critic: one multimodal critique per still (no OCR)
│   └── mux.py               loudness-normalized final mux + A/V gate (sync/silence/LUFS)
├── review.py         gate payload builder (previews, artifacts, options)
├── store.py          registry, artifact hashing, per-job lock
├── telemetry.py      JSONL event log + llm_calls captures
└── state.py          JobState channels
```

## Tests

```sh
uv run pytest            # offline (fake LLM + fake TTS)
```

- every engine module has unit tests (timing invariants, synth bounds, catalog
  validation, deterministic rendering, vision-critic contract)
- research search order is tested offline: Tavily preferred, Exa backup, ddgs last,
  no keys means no paid call, `ANIM_SEARCH_OFFLINE` skips search
- end-to-end graph tests drive full tiny jobs: all gates, auto-approve modes,
  audio reuse on visual-only redo, redo-from-any-stage, restart recovery
- storyboard self-healing is tested per scene: a failing shot re-rolls alone,
  falls back to a safe scene after 3 failures, and logs it all to telemetry
- QA loop is tested without a model: the critic never writes code, targets are routed
  by scope, the round cap parks at the human gate, and one vision transport failure
  degrades to pass instead of spinning rewrites
- HITL flows tested: feedback revision loop, manual edit re-ingestion, skip
  fallback, resume from a "fresh process", web feedback/approve to finish
- real-service checks are opt-in (`FIREWORKS_API_KEY` present) or run live:
  `uv run python scripts\e2e_fake.py` for a fast offline e2e

## Tiny mode & real runs

`--tiny` renders 270x480 @ 12fps with the real LLM/TTS — a full video in about a
minute. Drop the flag for the 1080x1920 @ 30fps deliverable (the render stage is
the slow part). The finished sample job `jobs/a01a8b828f` was produced with the
real Fireworks model in tiny mode, including a QA vision revision loop and a human
feedback revision.

"""Per-job telemetry: an append-only JSONL event log + raw LLM call captures.

Events land in jobs/<id>/telemetry.jsonl (one JSON object per line) and every real
LLM round-trip is additionally captured in full under jobs/<id>/llm_calls/. The
current job is bound per-thread by the Runner before the graph runs, so the shared
LLMClient can attribute its calls without knowing about jobs.
"""
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

_local = threading.local()
_seq_lock = threading.Lock()
_seq_next = 1  # global capture numbering so parallel scene-code calls never collide

# which pipeline stage each response schema belongs to
SCHEMA_STAGE = {"FactsSpec": "research", "ScriptSpec": "script", "ScenePlan": "shot_list",
                "SceneCode": "storyboard", "SceneSpec": "storyboard",
                "AudioSpec": "audio", "QaReport": "qa", "VisionCheck": "qa"}

MAX_TEXT = 50_000  # raw response/prompt chars kept per capture


def _ts() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _seed_seq(job_dir: Path) -> None:
    """Continue capture numbering from existing files (job resumed in a new process)."""
    global _seq_next
    with _seq_lock:
        if _seq_next > 1:
            return  # this process already numbered some captures
        n = 1
        d = Path(job_dir) / "llm_calls"
        if d.exists():
            for f in d.glob("*.json"):
                try:
                    n = max(n, int(f.name.split("_", 1)[0]) + 1)
                except (ValueError, IndexError):
                    pass
        _seq_next = n


def _next_call_no() -> int:
    global _seq_next
    with _seq_lock:
        n = _seq_next
        _seq_next += 1
        return n


def bind_job(job_dir: Path) -> None:
    """Bind this thread to a job's telemetry log (Runner._run_graph does this)."""
    _local.path = Path(job_dir) / "telemetry.jsonl"
    _seed_seq(Path(job_dir))


def unbind_job() -> None:
    _local.path = None


def log_event(kind: str, **fields) -> None:
    """Append one event to the bound job's telemetry log; no-op when unbound."""
    path = getattr(_local, "path", None)
    if not path:
        return
    rec = {"ts": _ts(), "kind": kind, **fields}
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass  # telemetry must never break the pipeline


def record_llm(schema: str, attempt: int, duration_s: float, prompt: str, raw: str,
               parsed: dict | None, error: str | None, model: str,
               usage: dict | None = None, fake: bool = False) -> None:
    """Record one LLM round-trip: a telemetry event + a full capture file."""
    n = _next_call_no()
    stage = SCHEMA_STAGE.get(schema, "unknown")
    rec = {"ts": _ts(), "kind": "llm", "schema": schema, "stage": stage, "attempt": attempt,
           "model": "fake" if fake else model, "duration_s": round(duration_s, 3),
           "prompt_chars": len(prompt), "raw_chars": len(raw),
           "input_tokens": (usage or {}).get("input_tokens"),
           "output_tokens": (usage or {}).get("output_tokens"),
           "total_tokens": (usage or {}).get("total_tokens"),
           "cost_est": None,  # filled by summarize() from configured rates
           "ok": error is None and parsed is not None, "error": error,
           "capture": f"llm_calls/{n:03d}_{schema.lower()}.json"}
    log_event("llm", **{k: v for k, v in rec.items() if k not in ("ts", "kind")})
    path = getattr(_local, "path", None)
    if not path:
        return
    try:
        cap_dir = path.parent / "llm_calls"
        cap_dir.mkdir(exist_ok=True)
        (cap_dir / f"{n:03d}_{schema.lower()}.json").write_text(json.dumps({
            "ts": rec["ts"], "schema": schema, "stage": stage, "attempt": attempt,
            "model": rec["model"], "duration_s": rec["duration_s"], "usage": usage,
            "prompt": prompt[:MAX_TEXT], "raw": raw[:MAX_TEXT],
            "parsed": parsed, "error": error}, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def extract_usage(resp) -> dict | None:
    """Token usage from a langchain AIMessage, across metadata shapes."""
    um = getattr(resp, "usage_metadata", None)
    if um and um.get("total_tokens"):
        return {"input_tokens": um.get("input_tokens"),
                "output_tokens": um.get("output_tokens"),
                "total_tokens": um.get("total_tokens")}
    tu = (getattr(resp, "response_metadata", None) or {}).get("token_usage") or {}
    if tu.get("total_tokens"):
        return {"input_tokens": tu.get("prompt_tokens"), "output_tokens": tu.get("completion_tokens"),
                "total_tokens": tu.get("total_tokens")}
    return None


def read_events(job_dir: Path) -> list[dict]:
    path = Path(job_dir) / "telemetry.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def summarize(events: list[dict], price_in: float = 0.0, price_out: float = 0.0) -> dict:
    """Aggregate: per-stage wall time, LLM call totals, token usage, est. cost."""
    stage_time: dict[str, float] = {}
    for e in events:
        if e.get("kind") == "stage" and e.get("stage"):
            stage_time[e["stage"]] = stage_time.get(e["stage"], 0.0) + float(e.get("duration_s", 0))
    calls = [e for e in events if e.get("kind") == "llm"]
    tin = sum(e.get("input_tokens") or 0 for e in calls)
    tout = sum(e.get("output_tokens") or 0 for e in calls)
    cost = (tin / 1e6 * price_in + tout / 1e6 * price_out) if (price_in or price_out) else None
    by_stage: dict[str, int] = {}
    for e in calls:
        by_stage[e.get("stage", "?")] = by_stage.get(e.get("stage", "?"), 0) + 1
    errors = [e for e in calls if not e.get("ok")]
    return {"stage_seconds": {k: round(v, 1) for k, v in sorted(stage_time.items())},
            "llm_calls": len(calls), "llm_calls_by_stage": by_stage,
            "llm_errors": len(errors),
            "input_tokens": tin or None, "output_tokens": tout or None,
            "total_tokens": (tin + tout) or None,
            "cost_est": (round(cost, 4) if cost is not None else None),
            "prices_per_m": {"input": price_in, "output": price_out} if cost is not None else None}

"""Small shared helpers."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

console = Console()

STAGE_ORDER = ["research", "script", "voice", "shot_list", "storyboard", "audio",
               "render", "qa", "encode", "mux"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run(cmd: list[str], *, label: str = "", timeout: int = 600) -> subprocess.CompletedProcess:
    """Run a subprocess, raising with context on failure."""
    if label:
        console.print(f"[dim]$ {label}[/dim]")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-1500:]
        raise RuntimeError(f"command failed ({' '.join(cmd[:3])}...): {tail}")
    return proc


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

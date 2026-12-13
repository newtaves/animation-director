"""Final mux: silent video + mix -> deliverable MP4 (loudness-normalized)."""
from pathlib import Path

from ..config import Settings
from ..utils import run


def mux(silent: Path, mix: Path, out: Path, settings: Settings) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run([settings.ffmpeg, "-y", "-v", "error",
         "-i", str(silent), "-i", str(mix),
         "-c:v", "copy",
         "-af", "alimiter=limit=0.8:attack=2:release=60,loudnorm=I=-14:TP=-1.5:LRA=9",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
         "-shortest", "-movflags", "+faststart", str(out)],
        label="mux final mp4")
    return out


def probe_duration(path: Path, settings: Settings) -> float:
    proc = run([settings.ffprobe, "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path)])
    return float(proc.stdout.strip())

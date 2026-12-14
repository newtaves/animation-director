"""Final mux: silent video + mix -> deliverable MP4 (loudness-normalized).

Also hosts the pre-delivery A/V gate: duration agreement between the silent
video and the audio mix, non-silence, and the integrated loudness (LUFS) of the
final file, measured with ffmpeg's ebur128 filter (no extra dependencies).
"""
import json
import re
import wave
from pathlib import Path

import numpy as np

from ..config import Settings
from ..utils import run

MAX_AV_DELTA_S = 0.15   # |silent.mp4 - mix.wav| above this is a pipeline bug
SILENCE_PEAK = 1e-4     # mix peak below this counts as silent audio
TARGET_LUFS = -14.0     # matches the loudnorm target in mux()
LUFS_WARN = 3.0         # warn (do not fail) outside this band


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


def mix_peak(mix: Path) -> float:
    """Peak sample magnitude of the mix (catches dead/silent audio exports)."""
    with wave.open(str(mix), "rb") as w:
        frames = w.getnframes()
        if frames == 0:
            return 0.0
        raw = w.readframes(frames)
        dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(w.getsampwidth(), np.int16)
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32) / float(2 ** (8 * w.getsampwidth() - 1))
    return float(np.abs(data).max(initial=0.0))


def measure_loudness(path: Path, settings: Settings) -> float | None:
    """Integrated loudness (LUFS) of a media file via ffmpeg ebur128; None if silent."""
    proc = run([settings.ffmpeg, "-hide_banner", "-nostats", "-i", str(path),
                "-map", "0:a", "-filter:a", "ebur128", "-f", "null", "-"],
               label="measure loudness (ebur128)")
    hits = re.findall(r"I:\s+(-?[\d.]+|-inf)\s+LUFS", proc.stderr or "")
    if not hits:
        return None
    v = hits[-1]
    return None if v == "-inf" else float(v)


def av_check(silent: Path, mix: Path, final: Path, settings: Settings) -> dict:
    """Full pre-delivery check. Raises on hard failures (desync or silent audio);
    loudness outside the band is a warning recorded in the report, not an error."""
    video_s = probe_duration(silent, settings)
    audio_s = probe_duration(mix, settings)
    delta = round(video_s - audio_s, 3)
    peak = mix_peak(mix)
    lufs = measure_loudness(final, settings)
    problems = []
    if abs(delta) > MAX_AV_DELTA_S:
        problems.append(f"audio/video duration mismatch: video {video_s:.2f}s vs mix {audio_s:.2f}s "
                        f"(delta {delta:+.2f}s > {MAX_AV_DELTA_S}s)")
    if peak < SILENCE_PEAK:
        problems.append("audio mix is silent (peak below threshold) — dead export refused")
    if lufs is not None and lufs < -60:
        problems.append("final file measures as silent audio (ebur128)")
    loudness_warn = None
    if lufs is not None and not problems and abs(lufs - TARGET_LUFS) > LUFS_WARN:
        loudness_warn = (f"final loudness {lufs:.1f} LUFS is outside {TARGET_LUFS:+.0f} "
                         f"+/-{LUFS_WARN:.0f} (check the mix gains)")
    report = {"video_s": round(video_s, 3), "audio_s": round(audio_s, 3),
              "delta_s": delta, "mix_peak": round(peak, 5),
              "lufs": (round(lufs, 1) if lufs is not None else None),
              "ok": not problems, "problems": problems, "loudness_warn": loudness_warn}
    if problems:
        raise RuntimeError("A/V gate failed: " + "; ".join(problems))
    return report

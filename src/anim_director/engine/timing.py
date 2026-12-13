"""Voice track assembly: trim silence to frame 1, map clause and word timings."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from ..config import Settings
from .tts import fake_voice, synth_voice


def _decode_f32(mp3: Path, ffmpeg: str, sr: int) -> np.ndarray:
    raw = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(mp3), "-f", "f32le", "-acodec", "pcm_f32le",
         "-ac", "1", "-ar", str(sr), "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def _trim(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    win = int(0.010 * sr)
    n = len(x) // win
    if n == 0:
        return x, 0.0
    rms = np.sqrt(np.mean(x[: n * win].reshape(n, win) ** 2, axis=1))
    idx = np.where(rms > 0.006)[0]
    if len(idx) == 0:
        return x, 0.0
    start = max(0, int(idx[0]) * win - int(0.020 * sr))
    end = min(len(x), (int(idx[-1]) + 1) * win + int(0.060 * sr))
    return x[start:end], start / sr


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def build_voice_track(script_text: str, out_dir: Path, settings: Settings,
                      use_fake: bool = False) -> dict:
    """Produce vo.wav, words_new.json, sentences.json in out_dir; return timings dict."""
    sr = settings.sample_rate
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp3 = out_dir / "vo_raw.mp3"
    synth = fake_voice if use_fake else synth_voice
    words_raw = synth(script_text, mp3, settings.voice, settings.voice_rate)

    x = _decode_f32(mp3, settings.ffmpeg, sr)
    trim, offset = _trim(x, sr)
    duration = len(trim) / sr

    pcm16 = (np.clip(trim, -1, 1) * 32767).astype(np.int16)
    import wave
    with wave.open(str(out_dir / "vo.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm16.tobytes())

    words = []
    for wd in words_raw:
        s = max(0.0, wd["s"] - offset)
        e = min(duration, max(wd["e"] - offset, s + 0.05))
        words.append({"w": wd["w"], "s": round(s, 3), "e": round(e, 3)})

    sentences = []
    pos = 0
    for i, sent in enumerate(split_sentences(script_text)):
        n = len(sent.replace("—", " ").split())
        if pos + n > len(words):
            n = len(words) - pos
        if n <= 0:
            break
        sentences.append({"i": i, "text": sent, "w0": pos, "w1": pos + n,
                          "t0": words[pos]["s"], "t1": words[pos + n - 1]["e"]})
        pos += n

    timings = {"duration": round(duration, 3), "words": words, "sentences": sentences,
               "offset": round(offset, 3)}
    json.dump(words, open(out_dir / "words_new.json", "w", encoding="utf-8"), indent=1)
    json.dump(sentences, open(out_dir / "sentences.json", "w", encoding="utf-8"), indent=1)
    return timings

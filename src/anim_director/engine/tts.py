"""Text-to-speech with word boundaries (edge-tts)."""
import asyncio
from pathlib import Path

import edge_tts


def synth_voice(text: str, out_mp3: Path, voice: str, rate: str = "+6%") -> list[dict]:
    """Synthesize `text` to `out_mp3`; return raw word boundaries [{w,s,e}] (untrimmed seconds)."""
    async def _run() -> list[dict]:
        comm = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
        words: list[dict] = []
        audio = bytearray()
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                words.append({"w": chunk["text"],
                              "s": chunk["offset"] / 1e7,
                              "e": (chunk["offset"] + chunk["duration"]) / 1e7})
        Path(out_mp3).parent.mkdir(parents=True, exist_ok=True)
        Path(out_mp3).write_bytes(bytes(audio))
        return words

    return asyncio.run(_run())


def fake_voice(text: str, out_mp3: Path, voice: str, rate: str = "+6%") -> list[dict]:
    """Offline TTS stand-in: writes a 2 kHz beep WAV-as-mp3-named file and uniform timings.

    Only for tests/tiny offline mode. Produces valid word boundary data so downstream
    timing/caption code is exercised without network.
    """
    import wave
    import numpy as np
    sr = 22050
    words = text.split()
    per = 0.32
    n = int(len(words) * per * sr)
    t = np.arange(n) / sr
    sig = (0.4 * np.sin(2 * np.pi * 2000 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t)))
    sig[int(n * 0.98):] = 0  # trailing silence so trimming has something to do
    pcm = (np.clip(sig, -1, 1) * 32767).astype(np.int16)
    Path(out_mp3).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_mp3), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return [{"w": w, "s": i * per, "e": (i + 1) * per} for i, w in enumerate(words)]

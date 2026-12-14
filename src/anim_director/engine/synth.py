"""Procedural soundtrack: audio_spec (JSON) -> mix.wav. Deterministic given the spec."""
import os
import wave
from pathlib import Path

import numpy as np
from scipy import signal

from ..config import Settings

CHORDS: dict[str, list[float]] = {
    "Dm": [146.83, 174.61, 220.00],
    "F": [174.61, 220.00, 261.63],
    "Bb": [116.54, 146.83, 174.61],
    "Gm": [98.00, 116.54, 146.83],
    "A": [110.00, 138.59, 164.81],
    "D": [146.83, 185.00, 220.00],
    "C": [130.81, 164.81, 196.00],
    "G": [98.00, 123.47, 146.83],
    "Am": [110.00, 130.81, 164.81],
    "Em": [164.81, 196.00, 246.94],
    "Cm": [130.81, 155.56, 196.00],
    "Fm": [174.61, 207.65, 261.63],
}

_DEFAULT_GAIN = {"whoosh": 0.55, "thunder": 0.55, "zap": 0.35, "pop": 0.16,
                 "chime": 0.55, "glock": 0.6, "riser": 0.55, "impact": 0.85, "heartbeat": 0.5}


def default_audio_spec(timings: dict, total: float) -> dict:
    """Fallback spec derived purely from sentence timings (used with fake/no LLM)."""
    sentences = timings.get("sentences", [])
    chords = [{"start": 0.0, "end": total * 0.45, "name": "Dm"},
              {"start": total * 0.45, "end": total * 0.85, "name": "Gm"},
              {"start": total * 0.85, "end": total, "name": "D"}]
    cues: list[dict] = []
    starts = [s["t0"] for s in sentences]
    n = len(starts)
    for i, st in enumerate(starts[1:], 1):
        if i % 2 == 0 or i == n - 1:
            cues.append({"type": "whoosh", "t": max(0.0, st - 0.20), "gain": 0.55, "pan": -0.2})
        else:
            cues.append({"type": "pop", "t": st + 0.05, "gain": 0.3, "pan": 0.15 * (-1) ** i})
    if total > 2.5:
        if n:
            cues.append({"type": "impact", "t": starts[-1], "gain": 0.6, "pan": 0.0})
        cues.append({"type": "chime", "t": total - 1.9, "gain": 0.5, "pan": 0.0})
    return {"chords": chords, "cues": cues, "duck_depth": 0.55, "pad_gain": 0.16, "pizz_gain": 0.32}


# ---------------- primitives ----------------
def _tarr(dur: float, sr: int) -> np.ndarray:
    return np.arange(int(dur * sr)) / sr


def _adsr(n: int, sr: int, a=0.01, d=0.1, s=0.8, r=0.2) -> np.ndarray:
    a, d, r = max(1, int(a * sr)), max(1, int(d * sr)), max(1, int(r * sr))
    e = np.ones(n)
    at = np.linspace(0, 1, min(a, n)); e[: len(at)] = at
    if a < n:
        dd = np.linspace(1, s, min(d, n - a)); e[a: a + len(dd)] = dd
        e[a + len(dd):] = s
    if r < n:
        e[-r:] *= np.linspace(1, 0, r)
    return e


def _bp(x, lo, hi, sr, order=2):
    b, a = signal.butter(order, [lo / (sr / 2), hi / (sr / 2)], btype="band")
    return signal.lfilter(b, a, x)


def _lp(x, fc, sr, order=2):
    b, a = signal.butter(order, fc / (sr / 2), btype="low")
    return signal.lfilter(b, a, x)


def _hp(x, fc, sr, order=2):
    b, a = signal.butter(order, fc / (sr / 2), btype="high")
    return signal.lfilter(b, a, x)


class Synth:
    def __init__(self, sr: int, seed: int = 7):
        self.sr = sr
        self.rng = np.random.default_rng(seed)

    def whoosh(self, dur=0.40):
        n = int(dur * self.sr); t = np.arange(n) / self.sr
        noise = self.rng.standard_normal(n)
        m = (t / dur) ** 1.6
        sig = _bp(noise, 250, 1200, self.sr) * (1 - m) + _bp(noise, 1400, 6000, self.sr) * m
        return sig * np.sin(np.pi * t / dur) ** 1.4 * 0.8

    def thunder(self, dur=1.9, f0=85):
        t = _tarr(dur, self.sr)
        rumble = np.sin(2 * np.pi * np.cumsum(f0 * np.exp(-t * 2.2) + 28) / self.sr)
        noise = _lp(self.rng.standard_normal(len(t)), 260, self.sr)
        crack = _bp(self.rng.standard_normal(len(t)), 1800, 8000, self.sr) * np.exp(-t * 30) * 0.35
        sig = rumble * np.exp(-t * 1.7) * 0.7 + noise * np.exp(-t * 2.6) * 0.9 + crack
        return sig * _adsr(len(t), self.sr, a=0.004, d=0.15, s=0.9, r=0.3)

    def zap(self, dur=0.35):
        t = _tarr(dur, self.sr)
        f = 1500 * np.exp(-t * 9) + 160
        sig = np.sin(2 * np.pi * np.cumsum(f) / self.sr) * np.exp(-t * 7)
        nz = _bp(self.rng.standard_normal(len(t)), 2500, 9000, self.sr) * np.exp(-t * 18) * 0.5
        return (sig + nz) * 0.55

    def pop(self, f=620, dur=0.16):
        t = _tarr(dur, self.sr)
        f = f * (1 + 5 * t)
        return np.sin(2 * np.pi * np.cumsum(f) / self.sr) * np.exp(-t * 26) * 0.5

    def chime(self, f=880, dur=1.2):
        t = _tarr(dur, self.sr)
        sig = np.zeros(len(t))
        for k, a in [(1, 1.0), (2.01, 0.45), (3.0, 0.25), (4.2, 0.12)]:
            sig += a * np.sin(2 * np.pi * f * k * t) * np.exp(-t * (2.2 + 0.8 * k))
        return sig * 0.25

    def glock(self, f=880, dur=1.4):
        t = _tarr(dur, self.sr)
        sig = np.zeros(len(t))
        for k, a, d in [(1, 1.0, 2.0), (2.76, 0.5, 3.2), (5.40, 0.22, 5.0)]:
            sig += a * np.sin(2 * np.pi * f * k * t) * np.exp(-t * d)
        return sig * 0.45 * 0.45

    def pizz(self, f, dur=0.55, gain=0.5):
        t = _tarr(dur, self.sr)
        sig = np.zeros(len(t))
        for k in range(1, 7):
            sig += (1.0 / k) * np.sin(2 * np.pi * f * k * (1 + 0.0007 * k) * t) * np.exp(-t * (3.0 + 1.6 * k))
        return sig * np.minimum(1, t / 0.004) * gain * 0.4

    def pad(self, freqs, dur, gain=0.16):
        t = _tarr(dur, self.sr)
        sig = np.zeros(len(t))
        for f in freqs:
            for det in (-0.003, 0.0, 0.003):
                sig += signal.sawtooth(2 * np.pi * f * (1 + det) * t + self.rng.uniform(0, 6))
        sig = _lp(sig / (len(freqs) * 3), 1100, self.sr)
        return sig * _adsr(len(t), self.sr, a=0.35, d=0.3, s=0.85, r=0.6) * gain

    def riser(self, dur=1.5):
        n = int(dur * self.sr); t = np.arange(n) / self.sr
        noise = self.rng.standard_normal(n)
        sweep = _bp(noise, 600, 2400, self.sr) * (t / dur) + _bp(noise, 2400, 8000, self.sr) * (t / dur) ** 2
        f = 220 * np.exp(t / dur * np.log(6))
        tone = np.sin(2 * np.pi * np.cumsum(f) / self.sr) * 0.35
        ticks = np.zeros(n)
        for k in range(14):
            tt = int((dur * (k / 14) ** 1.7) * self.sr)
            if tt < n:
                m = min(300, n - tt)
                ticks[tt: tt + m] += np.sin(2 * np.pi * 2600 * np.arange(m) / self.sr) * np.exp(-np.arange(m) / 60)
        return (sweep * 0.8 + tone + ticks * 0.3) * (t / dur) ** 1.2

    def heartbeat(self):
        t = _tarr(0.55, self.sr)
        th = np.sin(2 * np.pi * 55 * t) * np.exp(-t * 22)
        sig = th.copy()
        i = int(0.17 * self.sr); j = min(len(t), i + len(th))
        sig[i:j] += th[: j - i] * 0.6
        return sig * 0.9

    def impact(self, dur=2.0):
        t = _tarr(dur, self.sr)
        f = 45 * np.exp(-t * 1.2) + 26
        sig = np.sin(2 * np.pi * np.cumsum(f) / self.sr) * np.exp(-t * 1.4)
        nz = _lp(self.rng.standard_normal(len(t)), 180, self.sr) * np.exp(-t * 3.0) * 0.8
        return (sig + nz) * 0.9


def build_mix(audio_spec: dict, vo_wav: Path, out_wav: Path, total: float,
              settings: Settings, seed: int = 7) -> dict:
    """Render music + cues + ducked VO into a 16-bit stereo WAV. Returns stats."""
    sr = settings.sample_rate
    n_total = int(total * sr)
    sy = Synth(sr, seed)
    spec = audio_spec or {}
    depth = float(spec.get("duck_depth", 0.55))

    # voiceover
    with wave.open(str(vo_wav), "rb") as w:
        n_ch = w.getnchannels()
        vo = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    if n_ch > 1:  # a manually supplied VO may be stereo — fold to mono
        vo = vo.reshape(-1, n_ch).mean(axis=1)
    vo = _hp(vo, 90, sr)
    vo = np.tanh(vo * 1.5) / np.tanh(1.5)
    vo = vo / (np.max(np.abs(vo)) + 1e-9) * 0.9
    vo_buf = np.zeros(n_total); vo_buf[: min(len(vo), n_total)] = vo[:n_total]

    env = _lp(np.abs(vo_buf), 6, sr, order=1)
    duck = 1 - depth * np.clip(env / (np.max(env) + 1e-9) / 0.18, 0, 1)

    mix = np.zeros((2, n_total))
    mix[0] += vo_buf; mix[1] += vo_buf

    # music bed
    music = np.zeros((2, n_total))
    for seg in spec.get("chords", [{"start": 0, "end": total, "name": "Dm"}]):
        a = max(0.0, float(seg["start"])); b = min(total, float(seg["end"]))
        name = seg["name"] if seg["name"] in CHORDS else "Dm"
        if b - a < 0.3:
            continue
        freqs = CHORDS[name]
        place_n = int(b * sr) - int(a * sr)
        p = sy.pad(freqs, (b - a), gain=float(spec.get("pad_gain", 0.16)))[:place_n]
        for ch, pan in ((0, 0.0), (1, 0.0)):
            music[ch, int(a * sr): int(a * sr) + len(p)] += p
        root = freqs[0]
        pattern = [root, root * 1.5, root * 2, root * 1.5, freqs[1] * 2, root * 1.5, root * 2, freqs[2]]
        k = 0; tt = a + 0.25
        while tt < b - 0.12:
            g = float(spec.get("pizz_gain", 0.32))
            place_n = min(int(0.5 * sr), n_total - int(tt * sr))
            if place_n <= 0:
                break
            note = sy.pizz(pattern[k % len(pattern)], 0.5, g)[:place_n]
            pan = 0.15 * ((-1) ** k)
            l = np.sqrt((1 - pan) / 2); r = np.sqrt((1 + pan) / 2)
            music[0, int(tt * sr): int(tt * sr) + place_n] += note * l
            music[1, int(tt * sr): int(tt * sr) + place_n] += note * r
            tt += 0.25; k += 1

    # sfx cues
    cue_count = 0
    for cue in spec.get("cues", []):
        ctype = cue.get("type")
        if ctype not in _DEFAULT_GAIN:
            continue
        t0 = float(np.clip(float(cue.get("t", 0.0)), 0.0, max(0.0, total - 0.05)))
        gain = float(cue.get("gain", _DEFAULT_GAIN[ctype]))
        pan = float(np.clip(float(cue.get("pan", 0.0)), -1, 1))
        params = cue.get("params", {}) or {}
        fn = getattr(sy, ctype, None)
        if fn is None:
            continue
        try:
            sig = fn(**params) if params else fn()
        except TypeError:
            continue
        i = int(t0 * sr)
        m = min(len(sig), n_total - i)
        if m <= 0:
            continue
        l = np.sqrt((1 - pan) / 2); r = np.sqrt((1 + pan) / 2)
        mix[0, i: i + m] += sig[:m] * l * gain
        mix[1, i: i + m] += sig[:m] * r * gain
        cue_count += 1

    music *= duck
    mix *= 0.92
    mix += music * 0.85
    mix = np.tanh(mix * 1.15) / np.tanh(1.15)
    peak = float(np.max(np.abs(mix)) + 1e-9)
    mix = mix / peak * 0.89

    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(mix, -1, 1).T * 32767).astype(np.int16).tobytes())
    return {"duration": total, "peak": round(float(np.max(np.abs(mix))), 3),
            "rms": round(float(np.sqrt(np.mean(mix ** 2))), 3), "cues_used": cue_count}

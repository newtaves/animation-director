"""Audio synth: spec -> mix invariants and cue clamping."""
from anim_director.engine.synth import Synth, build_mix, default_audio_spec


def _settings(settings):
    return settings


def test_default_spec_and_mix(settings, tmp_path):
    timings = {"sentences": [{"t0": 0.5, "t1": 2.0, "text": "a"},
                             {"t0": 2.4, "t1": 4.0, "text": "b"}]}
    spec = default_audio_spec(timings, total=6.5)
    assert spec["chords"][0]["start"] == 0 and abs(spec["chords"][-1]["end"] - 6.5) < 1e-6
    assert any(c["type"] == "whoosh" for c in spec["cues"])
    (tmp_path / "vo.wav").write_bytes(b"")  # placeholder; build_mix reads via wave, so write a real one below
    import wave
    import numpy as np
    with wave.open(str(tmp_path / "vo.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100)
        w.writeframes((np.zeros(44100, dtype=np.float32) * 32767).astype(np.int16).tobytes())
    stats = build_mix(spec, tmp_path / "vo.wav", tmp_path / "mix.wav", 6.5, settings)
    assert stats["peak"] <= 0.9
    assert stats["duration"] == 6.5
    assert stats["cues_used"] >= 3
    import wave as _w
    with _w.open(str(tmp_path / "mix.wav"), "rb") as w:
        assert w.getnframes() == int(6.5 * 44100)


def test_cues_clamped_to_total(settings, tmp_path):
    import wave
    import numpy as np
    vo = tmp_path / "vo.wav"
    with wave.open(str(vo), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100)
        w.writeframes((np.zeros(4410, dtype=np.float32)).astype(np.int16).tobytes())
    spec = {"chords": [{"start": 0, "end": 1, "name": "Dm"}],
            "cues": [{"type": "impact", "t": 99, "gain": 0.5},
                     {"type": "bogus", "t": 0.1},
                     {"type": "zap", "t": 0.2, "gain": 0.3}]}
    stats = build_mix(spec, vo, tmp_path / "mix.wav", 1.0, settings)
    assert stats["cues_used"] == 2  # impact clamped into range, bogus dropped


def test_synth_primitives_shapes():
    sy = Synth(22050, seed=3)
    for name, args in [("whoosh", {}), ("thunder", {}), ("zap", {}), ("pop", {}),
                       ("chime", {}), ("glock", {}), ("riser", {}), ("heartbeat", {}), ("impact", {})]:
        sig = getattr(sy, name)(**args)
        import numpy as np
        assert len(sig) > 0 and np.isfinite(sig).all()

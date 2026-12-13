"""Voice timing engine invariants (offline fake TTS)."""
from anim_director.engine.timing import build_voice_track, split_sentences


def test_split_sentences():
    s = split_sentences("One. Two? Three! Four")
    assert s == ["One.", "Two?", "Three!", "Four"]


def test_build_voice_track(store, settings, tmp_path):
    text = ("Lightning hits somewhere on Earth every second. "
            "But what if every bolt hit the same spot? "
            "The ground would melt into glass.")
    t = build_voice_track(text, tmp_path / "audio", settings, use_fake=True)
    assert t["duration"] > 1.0
    assert len(t["words"]) == len(text.split())
    # trimmed to frame 1: first word starts almost at zero
    assert t["words"][0]["s"] < 0.2
    # monotonic, within duration
    prev = 0.0
    for w in t["words"]:
        assert w["e"] > w["s"] >= prev - 1e-6
        prev = w["e"]
        assert w["e"] <= t["duration"] + 1e-6
    # sentence boundaries map to words
    assert t["sentences"][0]["t0"] == t["words"][0]["s"]
    assert len(t["sentences"]) == 3
    # artifacts written
    for f in ("vo.wav", "words_new.json", "sentences.json"):
        assert (tmp_path / "audio" / f).exists()

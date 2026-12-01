import numpy as np

from openclipengine.highlights import (
    per_second_score,
    pick_windows,
    speech_bonus,
)


def test_score_dimensions():
    score, features = per_second_score(
        np.array([-40.0, -20.0, -10.0]),
        [1.0],
        3.0,
    )
    assert len(score) == 3
    assert np.isfinite(score).all()
    assert "loud" in features


def test_silent_video():
    score, _ = per_second_score(
        np.array([]), [], 10.0
    )
    assert len(score) == 10
    assert np.isfinite(score).all()


def test_non_overlapping_highlights():
    score = np.arange(60, dtype=float)
    clips = pick_windows(
        score, {}, 10, 3, 60
    )
    assert len(clips) == 3

    clips.sort(key=lambda c: c["start"])

    for a, b in zip(clips, clips[1:]):
        assert a["end"] <= b["start"]


def test_clip_duration():
    score = np.ones(20)
    clips = pick_windows(
        score, {}, 10, 1, 20
    )
    assert clips[0]["end"] - clips[0]["start"] == 10


def test_empty_speech():
    bonus, reasons, hook = speech_bonus([], 10)
    assert bonus == 0
    assert reasons == []
    assert hook is None


def test_reaction_detection():
    words = [{"word": "Wow"}, {"word": "amazing"}]
    bonus, reasons, hook = speech_bonus(words, 5)
    assert bonus > 0
    assert "reaction-words" in reasons
    assert hook is not None

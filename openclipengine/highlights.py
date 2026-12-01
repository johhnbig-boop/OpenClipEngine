"""Highlight scoring from measurable signals only.

Signals: audio loudness (vs. the video's own baseline), sudden loudness jumps,
scene-cut density, and (pass 2) speech density + reaction keywords.
It does NOT recognise specific in-game events; 'reasons' says which signals fired.
"""
import re

import numpy as np

REACTION_WORDS = re.compile(
    r"\b(oh my god|omg|no way|what the|wow|bro|let'?s go|run|cops?|police|chase|crash|"
    r"insane|crazy|wait|holy|look at|oh no|yes+|hahaha?|lol)\b", re.I)


def _z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-6 else np.zeros_like(x)


def per_second_score(loud_db, cuts, duration, chat=None):
    n = max(int(np.ceil(duration)), 1)
    loud = np.full(n, loud_db.min() if len(loud_db) else -60.0)
    loud[: min(n, len(loud_db))] = loud_db[:n]
    jump = np.clip(np.diff(loud, prepend=loud[0]), 0, None)
    cut = np.zeros(n)
    for t in cuts:
        if int(t) < n:
            cut[int(t)] += 1
    feats = {"loud": _z(loud), "jump": _z(jump), "cuts": _z(cut)}
    score = 0.5 * feats["loud"] + 0.3 * feats["jump"] + 0.2 * feats["cuts"]
    if chat is not None and np.sum(chat) > 0:  # Live chat bursts (already shifted for chat lag)
        feats["chat"] = _z(np.resize(chat, n))
        score = 0.35 * feats["loud"] + 0.2 * feats["jump"] + 0.1 * feats["cuts"] + 0.35 * feats["chat"]
    return score, feats


def pick_windows(score, feats, length, count, duration):
    """Greedy non-overlapping windows with the highest mean score."""
    L = int(min(length, duration))
    if L <= 0:
        return []
    csum = np.concatenate([[0], np.cumsum(score)])
    means = (csum[L:] - csum[:-L]) / L  # mean score of window starting at i
    taken = np.zeros(len(score), bool)
    out = []
    for i in np.argsort(-means):
        if len(out) >= count:
            break
        if taken[i:i + L].any():
            continue
        taken[i:i + L] = True
        reasons = [k for k, f in feats.items() if f[i:i + L].max() > 1.5]
        out.append({"start": float(i), "end": float(min(i + L, duration)),
                    "score": round(float(means[i]), 3), "reasons": reasons or ["relative-peak"]})
    return out


def speech_bonus(words, dur):
    """Adds score for talking/reactions; returns (bonus, reasons, hook_text)."""
    text = " ".join(w["word"] for w in words)
    hits = REACTION_WORDS.findall(text)
    wps = len(words) / max(dur, 1)
    reasons = (["speech"] if wps > 1 else []) + (["reaction-words"] if hits else [])
    hook = None
    if hits:  # use the first sentence-ish chunk around a reaction as a hook
        m = REACTION_WORDS.search(text)
        a, b = text.rfind(" ", 0, max(0, m.start() - 20)) + 1, text.find(" ", m.end() + 30)
        hook = text[a: b if b != -1 else len(text)].strip(" ,.") or None  # whole words only
    return 0.3 * min(wps, 3) + 0.5 * len(hits), reasons, hook

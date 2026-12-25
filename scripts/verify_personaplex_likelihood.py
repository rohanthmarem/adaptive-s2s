import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import personaplex_likelihood as pl
from personaplex_probe import DELIVERIES

frames, scored = pl.layout_reply([[11], [12, 13], [14, 15, 16, 17]])
assert frames == [0, 11, 3, 3, 0, 12, 13, 3, 0, 14, 15, 16, 17, 3] + [3] * pl.TAIL_FRAMES, frames
assert [f for f, s in zip(frames, scored) if s] == [11, 12, 13, 14, 15, 16, 17]
assert pl.echo_reply("It's eleven o'clock.") == "Wait, it's eleven o'clock?"
assert np.isclose(np.exp(pl.log_softmax(np.array([1.0, 2.0, 3.0]))).sum(), 1.0)
assert max(len(t.split()) for texts in pl.REPLIES.values() for t in texts) * pl.WORD_FRAMES + pl.TAIL_FRAMES < pl.REPLY_FRAMES
print("PASS: forced replies follow the model's text-stream rhythm (EPAD, word tokens, PAD) and only word tokens count toward the content score")


def records(effect, contexts=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for context in range(contexts):
        for category in DELIVERIES:
            for index in range(2):
                prior = rng.normal(-20, 5)
                for delivery in DELIVERIES:
                    value = prior + rng.normal(0, 0.3) + (effect if category == delivery else 0.0)
                    rows.append({"context_id": f"c{context}", "category": category, "reply": f"{category}{index}", "delivery": delivery,
                                 "content": value, "total": value, "onset": 0.0})
    return rows


strong = pl.tone_report(records(1.0), boot=500)
flat = pl.tone_report(records(0.0), boot=500)
assert strong["diagonal_mean"] > 0.5 and strong["diagonal_ci95"][0] > 0 and strong["p_permutation"] < 0.01 and strong["decode_accuracy"] > 0.9, strong
assert abs(flat["diagonal_mean"]) < 0.15 and flat["p_permutation"] > 0.05 and flat["decode_accuracy"] < 0.5, flat
assert strong["matrix_reply_by_delivery"]["sad"]["sad"] > strong["matrix_reply_by_delivery"]["sad"]["happy"]
print("PASS: the tone score compares each reply with itself across deliveries, finds a planted preference for matched replies, and stays null without one")

echo = [{"context_id": f"c{c}", "category": "echo", "reply": f"s{s}", "own": s == c, "content": (-5.0 if s == c else -9.0), "tokens": 5}
        for c in range(4) for s in range(4)]
assert pl.echo_report(echo) == {"contexts": 4, "candidates": 4, "own_sentence_top1": 1.0, "mean_rank": 1.0}
print("PASS: the echo control ranks a reply that repeats the caller's own sentence against the other sentences")

onsets = [{"context_id": c, "delivery": d, "onset": {"neutral": -1.0, "sad": -3.0}[d] + i, "reply": r}
          for i, c in enumerate(["a", "b"]) for d in ("neutral", "sad") for r in ("x", "y")]
assert pl.onset_by_delivery(onsets) == {"neutral": -0.5, "sad": -2.5}
print("PASS: the reply-onset log-probability is reported once per conversation and delivery, not as a per-reply tone score, since it is the same frame for every reply")

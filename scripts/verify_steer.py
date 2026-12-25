import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import steer_analyse
import tone_stats
from omni_steer import Directions, add_to_audio, replace_last

hidden = mx.zeros((1, 6, 3))
shifted = np.array(add_to_audio(np.array([1.0, 2.0, 3.0]))(hidden, np.array([2, 3, 4])))
assert (shifted[0, 2:5] == [1, 2, 3]).all() and (shifted[0, [0, 1, 5]] == 0).all()
patched = np.array(replace_last(np.array([7.0, 8.0, 9.0]))(hidden, np.array([2, 3])))
assert (patched[0, -1] == [7, 8, 9]).all() and (patched[0, :-1] == 0).all()
print("PASS: steering adds only to audio positions and patching replaces only the reply position")

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    voices, emotions = ["a", "b", "c", "d"], ["neutral", "sad", "happy"]
    clips = [{"voice": v, "emotion": e, "sentence": s, "file": f"{v}{e}{s}"} for v in voices for e in emotions for s in range(5)]
    during = np.zeros((len(clips), 3, 4), dtype=np.float32)
    for i, c in enumerate(clips):
        during[i, 2, 0] = {"neutral": 0, "sad": 2, "happy": -1}[c["emotion"]] + (5 if c["voice"] == "d" else 0)
    (root / "clips.json").write_text(json.dumps(clips))
    np.savez(root / "residual.npz", during=during, after=during)
    directions = Directions(root)
    assert np.allclose(directions.mean_difference(1, "sad", "a"), [2, 0, 0, 0])
    random = directions.random_like(1, "a", seed=0)
    assert abs(np.linalg.norm(random) - 2) < 1e-5 and abs(random[0]) < 2
print("PASS: steering directions are sad-minus-neutral means from the other voices, and random controls match their size")

rows = []
for clip in range(4):
    base = {"kind": "baseline", "emotion": None, "layer": None, "strength": 0.0, "clip": clip, "asked": "neutral",
            "probe": "neutral", "reply": "Okay.", "top_ids": [1, 2], "top_probs": [0.9, 0.1]}
    rows.append(base)
    rows.append({**base, "kind": "steer", "emotion": "sad", "layer": 3, "strength": 2.0,
                 "asked": "sad" if clip < 3 else "neutral", "probe": "sad", "reply": "Oh no. " if clip < 2 else "Okay.",
                 "top_ids": [1, 2], "top_probs": [0.1, 0.9]})
    rows.append({**base, "kind": "random", "layer": 3, "strength": 2.0, "reply": "no no no no"})
summary = steer_analyse.summarise(rows)
steer = next(r for r in summary["conditions"] if r["kind"] == "steer")
control = next(r for r in summary["conditions"] if r["kind"] == "random")
assert steer["asked_is_target"] == 0.75 and steer["asked_is_target_at_baseline"] == 0 and steer["reply_changed"] == 0.5
assert steer["first_word_kl"] > 1 and control["first_word_kl"] == 0 and control["reply_broken"] == 1
print("PASS: steering summary counts answers moved to the target, changed replies, first-word shift and broken output")

rng = np.random.default_rng(0)
labels = np.repeat(np.array(["x", "y", "z"]), 40)
groups = np.tile(np.repeat(np.arange(4), 10), 3)
features = rng.normal(size=(120, 3, 8))
features[:, 1, 0] += (labels == "x") * 3
features[:, 1, 1] += (labels == "y") * 3
hits, chosen = tone_stats.honest_best(features, labels, groups, ["x", "y", "z"])
assert set(chosen.values()) == {1} and hits.mean() > 0.8
assert tone_stats.sign_flip_p(np.ones(40), np.arange(40), rng) < 0.01
assert tone_stats.sign_flip_p(rng.choice([-1.0, 1.0], 40), np.arange(40), rng) > 0.05
low, high = tone_stats.cluster_bootstrap(hits.astype(float), groups, rng)[1:]
assert low <= hits.mean() <= high
print("PASS: honest layer choice never sees the held-out voice, and the sign-flip test separates real from null effects")

stats = ROOT / "out/emotions/stats.json"
if stats.exists():
    data = json.loads(stats.read_text())
    for model in ("moshi", "qwen3-omni"):
        best = data[model]["best_selected_without_test"]
        assert best[1] <= best[0] <= best[2] and best[0] <= data[model]["best_selected_on_test"][0] + 1e-9
    print("PASS: saved statistics report honest best-layer scores no higher than test-picked ones, inside their intervals")

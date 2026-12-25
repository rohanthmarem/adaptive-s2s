import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import probe_analyse as pa
from personaplex_probe import DELIVERIES, FRAME

row = {"context_id": "c", "seed": 0, "delivery": "sad", "events": [{"start_frame": 0, "end_frame": 3}, {"start_frame": 5, "end_frame": 9}],
       "pieces": ["Hi", "PAD"] + ["EPAD"] * 3 + [" Oh", "PAD", " no", "EPAD"]}
agent = np.arange(12 * FRAME, dtype=np.float32)
assert pa.response_audio(row, agent)[0] == 5 * FRAME and len(pa.response_audio(row, agent)) == 7 * FRAME
assert pa.response_text(row) == "Oh no" and pa.run_key(row) == "c-s0-sad"
print("PASS: the response window starts where the target delivery starts, so it holds only what the delivery could have changed")

rng = np.random.default_rng(0)
rows, planted, noise = [], [], []
for context in range(12):
    for seed in range(2):
        for index, delivery in enumerate(DELIVERIES):
            rows.append({"context_id": f"c{context}", "seed": seed, "delivery": delivery})
            planted.append(np.r_[np.eye(4)[index] * 2 + rng.normal(0, 0.5, 4), rng.normal(0, 1, 4)])
            noise.append(rng.normal(0, 1, 8))
labels = [r["delivery"] for r in rows]
groups = [r["context_id"] for r in rows]
blocks = [f"{r['context_id']}-{r['seed']}" for r in rows]
strong = pa.decodability(planted, labels, groups, blocks, permutations=30)
null = pa.decodability(noise, labels, groups, blocks, permutations=30)
assert strong["accuracy"] > 0.8 and strong["p"] < 0.05 and strong["chance"] == 0.25, strong
assert null["accuracy"] < 0.45 and null["p"] > 0.05, null
shuffled = pa.shuffle_within(labels, blocks, np.random.default_rng(1))
assert all(sorted(shuffled[i:i + 4]) == sorted(DELIVERIES) for i in range(0, len(rows), 4))
words = {"neutral": "okay sure", "sad": "oh no sorry", "angry": "calm down", "happy": "great awesome"}
text = pa.decodability([words[l] + " the thing" for l in labels], labels, groups, blocks, model="text", permutations=10)
assert text["accuracy"] == 1.0, text
print("PASS: decodability recovers a planted delivery signal above a within-conversation permutation null and stays at chance on noise")

judges = {}
for context in range(6):
    for seed in range(3):
        for delivery in DELIVERIES:
            valence = {"neutral": 0.1, "sad": -0.3, "angry": -0.2, "happy": 0.5}[delivery] + rng.normal(0, 0.02)
            mixture = [0.0] * 7
            mixture[{"neutral": 0, "happy": 1, "sad": 2, "angry": 3}[delivery]] = 1.0
            judges[f"c{context}-s{seed}-{delivery}"] = {"mixture": mixture, "valence": valence, "arousal": 0.0, "dominance": 0.0, "speech_s": 2.0, "active_db": -20.0}
judges["c0-s0-happy"] = {"speech_s": 0.0, "active_db": None}
rows = [{"context_id": f"c{c}", "seed": s, "delivery": d} for c in range(6) for s in range(3) for d in DELIVERIES]
deltas = pa.paired_deltas(rows, judges, boot=200)
assert deltas["sad"]["valence"]["ci95"][1] < 0 and abs(deltas["sad"]["valence"]["mean"] + 0.4) < 0.05
assert deltas["happy"]["happy"]["mean"] == 1.0 and deltas["happy"]["contexts"] == 6
assert deltas["seed_noise_floor_abs"]["valence"] < 0.05 and deltas["seed_noise_floor_abs"]["sad"] == 0
assert pa.judge_features(judges["c0-s0-happy"])[-1] == 0.0 and len(pa.judge_features(judges["c1-s0-sad"])) == 13
print("PASS: paired deltas compare each delivery with neutral in the same conversation and seed, skip silent replies, and report a neutral-vs-neutral seed noise floor")

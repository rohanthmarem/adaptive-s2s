import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import trelis_bursts
import trelis_entrainment

rate = trelis_bursts.FRAME_RATE
row = pd.Series({
    "start_sample": 48000 * 10, "audio": {"sample_rate": 48000}, "folder": "f", "recording_id": "r", "tokens": {"key": "k", "frames": 2000},
    "words": [{"start_s": t / rate, "end_s": (t + 3) / rate} for t in range(0, 2000, 3) if not 397 <= t < 410 and not 1197 <= t < 1215],
    "vocal_bursts": [{"burst_class": "laugh", "counted": "True", "label": "Chuckle", "label_probability": 0.9,
                      "start_sample": 48000 * 10 + 400 * 3840, "end_sample": 48000 * 10 + 408 * 3840},
                     {"burst_class": "mumble", "counted": "False", "label": "Low Mumble", "label_probability": 0.9,
                      "start_sample": 48000 * 10 + 900 * 3840, "end_sample": 48000 * 10 + 905 * 3840}]})
speech, nonverbal, laughs = trelis_bursts.masks(row, 2000)
assert laughs == [(400, 408, "Chuckle", 0.9)], laughs
assert nonverbal[398:410].all() and not nonverbal[900:905].any() and not speech[401:409].any() and speech[300]
event = trelis_bursts.plan_event(row, 2000, speech, nonverbal, laughs[0], np.random.default_rng(0))
laugh, control = event["windows"]["laugh"], event["windows"]["control"]
assert laugh["start"] == 400 - trelis_bursts.PRE and event["span"] == trelis_bursts.PRE + 8 + trelis_bursts.POST
assert abs(control["start"] - laugh["start"]) >= event["span"] and not nonverbal[control["start"]:control["start"] + event["span"]].any()
assert min(laugh["post"]) >= trelis_bursts.PRE + 8 + trelis_bursts.GAP and max(laugh["pre"]) < trelis_bursts.PRE - 6
pause = trelis_bursts.pause_window(row, event, np.random.default_rng(0))
silent = pause["start"] + trelis_bursts.PRE
assert not speech[silent:silent + 8].any() and not nonverbal[pause["start"]:pause["start"] + event["span"]].any() and len(pause["post"]) >= trelis_bursts.MIN_POST
print("PASS: laugh events map 48 kHz burst samples onto Mimi frames and pair each laugh with a burst-free window at the same positions, or around a silent pause of the same length")

states = np.zeros((20, 3, 4))
states[5:8, 1] = 1.0
summary = trelis_bursts.summarise_window(states, np.linspace(0, 1, 20), {"laugh": [5, 6, 7], "pre": [0, 1], "post": [10, 11]})
assert np.allclose(summary["laugh"][1], 1.0) and np.allclose(summary["pre"], 0.0) and abs(summary["speak_laugh"] - np.linspace(0, 1, 20)[5:8].mean()) < 1e-6
rng = np.random.default_rng(0)
groups = np.repeat([f"g{i}" for i in range(30)], 2)
real = rng.normal(size=(60, 3, 8))
control = rng.normal(size=(60, 3, 8))
real[:, 2, 0] += 3.0
rows = trelis_bursts.paired_probe(real, control, groups, (1, 2))
assert rows[0]["layer"] == 0 and rows[0]["accuracy"] < 0.65 and rows[1]["accuracy"] > 0.9 and rows[1]["ci"][0] > 0.8, rows
print("PASS: the paired laugh probe finds a planted layer signal across held-out recordings and stays near chance without it")


def pairs_from(a, b, recordings):
    return [{"recording": r, "a": {"z": x, "tag": "happy" if x > 0 else "neutral"}, "b": {"z": y, "tag": "happy" if y > 0 else "neutral"}, "a_lagged": None}
            for x, y, r in zip(a, b, recordings)]


recordings = np.repeat(np.arange(40), 25)
values = rng.normal(size=1000)
shuffled = trelis_entrainment.within_recording_permutation(values, recordings, rng)
assert all(sorted(shuffled[recordings == r]) == sorted(values[recordings == r]) for r in range(40))
follows = trelis_entrainment.rate_test(pairs_from(values, values + rng.normal(size=1000), recordings), rng)
independent = trelis_entrainment.rate_test(pairs_from(values, rng.normal(size=1000), recordings), rng)
assert follows["r_adjacent"] > 0.5 and follows["p"] < 0.01 and independent["p"] > 0.01, (follows, independent)
tags = trelis_entrainment.tag_test(pairs_from(values, values + rng.normal(size=1000), recordings), rng)
assert tags["agreement"] > tags["null_95"] and tags["p"] < 0.01
print("PASS: turn-following tests detect a planted speaker-to-speaker dependency against within-recording shuffles and not an independent one")

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import real_speech_analyse
import real_speech_prepare as prep

assert prep.parse_name("1001_IEO_HAP_MD") == {"actor": "1001", "sentence_code": "IEO", "emotion_code": "HAP", "level": "MD"}
assert prep.wanted(prep.parse_name("1001_IEO_HAP_MD")) and prep.wanted(prep.parse_name("1001_IEO_NEU_XX"))
assert not prep.wanted(prep.parse_name("1001_IEO_HAP_HI")) and prep.wanted(prep.parse_name("1001_DFA_SAD_XX"))
rows = [{"": "100002", "A": "0", "D": "0", "F": "0", "H": "3", "N": "6", "S": "0", "fileName": "1001_IEO_HAP_LO",
         "numResponses": "9", "agreement": "0.67", "emoVote": "N"},
        {"": "200002", "A": "0", "D": "0", "F": "0", "H": "9", "N": "0", "S": "0", "fileName": "1001_IEO_HAP_LO",
         "numResponses": "9", "agreement": "1", "emoVote": "H"}]
votes = prep.human_votes(rows)
assert votes["1001_IEO_HAP_LO"]["vote"] == "neutral" and votes["1001_IEO_HAP_LO"]["counts"]["happy"] == 3
sexes = {str(1000 + i): ("Female" if i % 2 else "Male") for i in range(1, 41)}
chosen = prep.choose_actors(sexes, 5)
assert chosen == prep.choose_actors(sexes, 5) and Counter(sexes[a] for a in chosen) == {"Female": 5, "Male": 5}
print("PASS: CREMA-D names, intensity choice, voice-only vote rows and balanced actor choice are read correctly")

rng = np.random.default_rng(0)
hits = rng.random(600) < 0.4
speakers = np.repeat(np.arange(20), 30)
mean, low, high = real_speech_analyse.speaker_bootstrap(hits, speakers, rng)
assert low < mean < high and high - low < 0.15
print(f"PASS: speaker-clustered bootstrap brackets the mean ({low:.2f} < {mean:.2f} < {high:.2f})")

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    names = ["neutral", "happy", "sad", "angry", "fearful", "disgusted"]
    manifest = [{"voice": f"s{v}", "sex": "x", "emotion": e, "sentence": s, "text": f"t{s}", "file": f"{v}_{s}_{e}",
                 "human_vote": e if (v + s) % 2 else "neutral", "human_agreement": 0.6, "human_raters": 10,
                 "human_counts": {n: (6 if n == e else 1) for n in names}}
                for v in range(8) for s in range(6) for e in names]
    (root / "manifest.json").write_text(json.dumps(manifest))
    labels = np.array([c["emotion"] for c in manifest])
    for model in real_speech_analyse.MODELS:
        (root / model).mkdir()
        during = rng.normal(size=(len(manifest), 4, 16))
        during[:, 2, :6] += np.eye(6)[[names.index(e) for e in labels]] * 4
        np.save(root / model / "neurons_mean.npy", rng.normal(size=(len(manifest), 3, 10)).astype(np.float16))
        extra = {}
        clips = [dict(c) for c in manifest]
        if model == "qwen3-omni":
            extra = {"top_ids": np.tile(np.arange(60), (len(manifest), 1)), "top_probs": np.full((len(manifest), 60), 1 / 60)}
            for c in clips:
                c["asked"] = "neutral"
            (root / model / "words_only.json").write_text(json.dumps({str(s): {"asked": "sad"} for s in range(6)}))
        np.savez(root / model / "residual.npz", during=during, after=during, **extra)
        (root / model / "clips.json").write_text(json.dumps(clips))
    real_speech_analyse.analyse(type("Args", (), {"root": root})())
    summary = json.loads((root / "summary.json").read_text())
    assert abs(summary["human_majority"][0] - 0.5 - 0.5 / 6) < 1e-9 and abs(summary["human_single_rater"] - 0.6) < 1e-9
    for model in real_speech_analyse.MODELS:
        assert summary[model]["best_layer"] == 1 and summary[model]["probe_best"][0] > 0.9
    qwen = summary["qwen3-omni"]
    assert abs(qwen["asked"][0] - 1 / 6) < 1e-9 and abs(qwen["words_only_asked"] - 1 / 6) < 1e-9
    assert qwen["output_head"][0] < 0.35
print("PASS: real-speech analysis scores humans, the planted tone layer, asked answers and a tone-blind output head correctly")

real = ROOT / "out/real/crema-d/manifest.json"
if real.exists():
    manifest = json.loads(real.read_text())
    counts = Counter(c["emotion"] for c in manifest)
    assert len(manifest) > 1600 and len({c["voice"] for c in manifest}) == 24
    assert max(counts.values()) - min(counts.values()) <= 2 and len(counts) == 6
    assert Counter(c["sex"] for c in manifest)["female"] > 800 and all(Path(c["file"]).exists() for c in manifest)
    print(f"PASS: real CREMA-D subset has {len(manifest)} clips from 24 actors, balanced across 6 emotions and both sexes")
summary_file = ROOT / "out/real/crema-d/summary.json"
if summary_file.exists():
    summary = json.loads(summary_file.read_text())
    for model in real_speech_analyse.MODELS:
        if model in summary:
            assert summary[model]["shuffled_best"] < 0.25 and summary[model]["probe_best"][1] <= summary[model]["probe_best"][0]
    print("PASS: real-speech summary has shuffled controls near chance and intervals around each probe score")

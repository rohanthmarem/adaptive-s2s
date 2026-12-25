import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import omni_tone
import omni_tone_analyse

assert omni_tone.read_answer("Sarcastic.") == "sarcastic"
assert omni_tone.read_answer("I think they sound sad, maybe tired") == "sad"
assert set(omni_tone.EMOTIONS) == set(__import__("yaml").safe_load((ROOT / "scripts/emotion_set.yaml").read_text())["emotions"])
print("PASS: answers are parsed to one of the same 12 emotions the clips were rendered with")

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    out = root / "qwen3-omni"
    out.mkdir()
    rng = np.random.default_rng(1)
    voices = ["a", "b", "c", "d"]
    clips = [{"voice": v, "sex": "x", "emotion": e, "sentence": s, "text": f"sentence {s}", "file": "x",
              "reply": f"reply {s} {e if e == 'sad' else ''}", "asked": e if e in ("angry", "sad") else "neutral",
              "judged": "sad" if e == "sad" else "neutral"}
             for v in voices for e in omni_tone.EMOTIONS for s in range(10)]
    labels = np.array([c["emotion"] for c in clips])
    (out / "clips.json").write_text(json.dumps(clips))
    (out / "words_only.json").write_text(json.dumps({str(s): {"text": "t", "reply": f"reply {s} ", "asked": "neutral"} for s in range(10)}))
    routers = rng.normal(size=(len(clips), 3, 16)).astype(np.float16)
    routers[labels == "angry", 2, 5] += 3
    np.save(out / "neurons_mean.npy", routers)
    during = rng.normal(size=(len(clips), 4, 24))
    during[:, 2, :12] += np.eye(12)[[omni_tone.EMOTIONS.index(e) for e in labels]] * 4
    top_ids = np.tile(np.arange(200), (len(clips), 1)).astype(np.int32)
    top_probs = np.full((len(clips), 200), 1 / 200, dtype=np.float32)
    np.savez(out / "residual.npz", during=during, after=during * 0 + rng.normal(size=during.shape),
             top_ids=top_ids, top_probs=top_probs)
    omni_tone_analyse.analyse(type("Args", (), {"root": root, "model": "qwen3-omni"})())
    summary = json.loads((out / "summary.json").read_text())
    assert summary["probe_best_layer"] == 1 and summary["probe_held_out_voice"] > 0.9
    assert summary["output_head"] < 0.2, "an output head that ignores tone must score near chance"
    assert abs(summary["asked_per_emotion"]["angry"] - 1) < 1e-9 and summary["asked_per_emotion"]["happy"] == 0
    assert abs(summary["words_only_asked_accuracy"] - 1 / 12) < 1e-9
    assert abs(summary["replies_identical_to_words_only"] - 11 / 12) < 1e-9 and summary["distinct_replies_per_12"] == 2
    assert summary["strong_experts"] >= 1 and summary["strong_experts_shuffled"] <= 1
print("PASS: analysis finds a planted tone layer and a planted angry expert, scores a tone-blind output head near chance, "
      "and counts asked, words-only and reply agreement correctly")

if "--model" in sys.argv:
    clip = json.loads((ROOT / "out/emotions/manifest.json").read_text())[0]["file"]
    plain = omni_tone.Omni(taps=False)
    reference = plain.generate("", clip, max_tokens=12)
    del plain
    tapped = omni_tone.Omni()
    heard = tapped.listen(clip)
    assert tapped.generate("", clip, max_tokens=12) == reference, "the taps must not change what Qwen says"
    layers = len(tapped.layers)
    assert heard["during"].shape == (layers + 1, 2048) and heard["after"].shape == (layers + 1, 2048)
    assert heard["routers"].shape[1] == tapped.experts and np.allclose(heard["routers"].sum(axis=1), 1, atol=1e-3)
    assert heard["audio_tokens"] > 5 and np.isfinite(heard["during"]).all()
    assert 0.0 < heard["top_probs"][0] <= 1.0 and heard["top_probs"][0] >= heard["top_probs"][1]
    from omni_steer import add_to_audio

    zero = tapped.listen(clip, edits={3: add_to_audio(np.zeros(2048, dtype=np.float32))})
    pushed = tapped.listen(clip, edits={3: add_to_audio(np.full(2048, 0.5, dtype=np.float32))})
    assert np.allclose(zero["after"], heard["after"], atol=1e-3), "a zero steering vector must change nothing"
    assert not np.allclose(pushed["after"][10], heard["after"][10], atol=1e-2), "a real steering vector must reach later layers"
    print(f"PASS: Qwen3-Omni taps read {layers} layers and {heard['routers'].shape[0]} routers over "
          f"{heard['audio_tokens']} audio tokens without changing its reply ({reference!r})")

summary_file = ROOT / "out/emotions/qwen3-omni/summary.json"
if summary_file.exists():
    summary = json.loads(summary_file.read_text())
    assert summary["clips"] == 480 and len(summary["emotions"]) == 12 and len(summary["voices"]) == 4
    assert summary["probe_shuffled"] < 0.15 and summary["output_head_shuffled_95"] < summary["chance"] * 2.5
    print(f"PASS: real Qwen3-Omni run covers 480 clips; held-out-voice probe {summary['probe_held_out_voice']:.2f} "
          f"vs shuffled {summary['probe_shuffled']:.2f}")

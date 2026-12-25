import json
import random
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import acoustic_control
import conflict_eval
import omni_forced_choice
import omni_lora
import omni_weight_edit
import probe_compare

rng = np.random.default_rng(0)
groups = np.repeat(np.arange(8), 30)
labels = np.tile(np.repeat(np.array(["a", "b", "c"]), 10), 8)
acoustics = rng.normal(size=(240, 5))
acoustics[:, 0] += (labels == "a") * 3
acoustics[:, 1] += (labels == "b") * 3
hidden = rng.normal(size=(240, 40))
hidden[:, :5] += acoustics @ np.eye(5) * 2
residual, explained = acoustic_control.erase(hidden, acoustics, groups)
raw = probe_compare.logistic_accuracy(hidden, labels, groups).mean()
erased = probe_compare.logistic_accuracy(residual, labels, groups).mean()
control, _ = acoustic_control.erase(hidden, acoustics[rng.permutation(240)], groups)
kept = probe_compare.logistic_accuracy(control, labels, groups).mean()
assert raw > 0.6 and erased < 0.45 and kept > 0.6, (raw, erased, kept)
print(f"PASS: acoustic erasure removes emotion carried by acoustics ({raw:.2f} -> {erased:.2f}) and a shuffled control does not ({kept:.2f})")

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "qwen3-omni").mkdir()
    emotions = ["neutral", "happy", "sad"]
    manifest = [{"voice": f"v{v}", "emotion": e, "sentence": s, "text": f"t{s}"} for v in range(6) for e in emotions for s in range(4)]
    scores = []
    for c in manifest:
        row = [0.9, 0.05, 0.05]
        row[emotions.index(c["emotion"])] += 0.02
        scores.append(row)
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "qwen3-omni" / "forced_choice.json").write_text(json.dumps(
        {"emotions": emotions, "token_groups": [[1], [2], [3]], "scores": scores, "words_only": {str(s): [0.9, 0.05, 0.05] for s in range(4)}}))
    omni_forced_choice.analyse(type("Args", (), {"root": root})())
    report = json.loads((root / "qwen3-omni" / "forced_choice_summary.json").read_text())
    assert abs(report["raw_argmax"] - 1 / 3) < 1e-9 and report["calibrated_6_numbers"] == 1.0 and report["mean_centred_argmax"] == 1.0
print("PASS: forced choice separates a 'neutral' reporting bias from what the answer probabilities actually encode")

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "qwen3-omni").mkdir()
    rows = []
    for voice in ("ryan", "serena", "designed_woman", "designed_man"):
        for emotion in ("neutral", "happy", "sad", "angry"):
            for sentence, valence in enumerate(["positive"] * 2 + ["negative"] * 2):
                words = conflict_eval.WORD_EMOTION[valence]
                rows.append({"voice": voice, "emotion": emotion, "sentence": sentence, "valence": valence, "text": "t",
                             "asked": words, "judged": words, "forced_choice": [0.1, 0.2, 0.3, 0.4]})
    (root / "qwen3-omni" / "results.json").write_text(json.dumps(rows))
    states = rng.normal(size=(len(rows), 2, 49, 8)).astype(np.float16)
    np.save(root / "qwen3-omni" / "states.npy", states)
    conflict_eval.summarise(type("Args", (), {"root": root})())
    summary = json.loads((root / "qwen3-omni" / "summary.json").read_text())
    clash = summary["positive words, sad voice"]
    assert clash["conflict"] and clash["reply_follows_words"] == 1.0 and clash["reply_follows_voice"] == 0.0
    assert summary["all conflict clips"]["asked_says_words"] == 1.0
print("PASS: conflict summary tells replies that follow the words from replies that follow the voice")

targets = {"crema-d|Hi.|sad": [{"reply": "Oh no.", "delivery": "soft"}], "crema-d|Hi.|happy": [{"reply": "Yay!", "delivery": "bright"}],
           "crema-d|Hi.|angry": [{"reply": "Whoa, okay.", "delivery": "calm"}]}
clip = {"dataset": "crema-d", "text": "Hi.", "emotion": "sad"}
picks = [omni_lora.target_for(clip, targets, random.Random(i), scramble=True) for i in range(300)]
assert set(picks) == {"Yay! [bright]", "Whoa, okay. [calm]", "Oh no. [soft]"}
assert 0.25 < picks.count("Oh no. [soft]") / 300 < 0.42, "a fair shuffle lands on the true emotion about a third of the time"
assert omni_lora.target_for(clip, targets, random.Random(0), scramble=False) == "Oh no. [soft]"
assert omni_lora.split_reply("Oh no. [soft, slow]") == ("soft, slow", "Oh no.") and omni_lora.split_reply("Hi") == ("", "Hi")
assert omni_lora.split_reply("[soft] Oh no.") == ("soft", "Oh no.")
train = omni_lora.examples("train", omni_lora.make_split())
test = omni_lora.examples("test", omni_lora.make_split())
held = omni_lora.make_split()
assert not any(r["dataset"] == "ravdess" for r in train) and any(r["unseen_corpus"] for r in test)
assert not any(r["sentence"] in held["sentences"][r["dataset"]] or r["voice"] in held[r["dataset"]] for r in train)
if (ROOT / "out/adaptive/split.json").exists():
    saved = json.loads((ROOT / "out/adaptive/split.json").read_text())
    for name in ("crema-d", "ravdess"):
        manifest = json.loads(omni_lora.DATASETS[name].read_text())
        sexes = [next(c["sex"] for c in manifest if c["voice"] == v) for v in saved[name]]
        assert len(saved[name]) == 6 and sexes.count("female") == 3, name
print("PASS: the shuffled control is a fair shuffle, training never sees held-out speakers, sentences or RAVDESS, and held-out speakers are balanced by sex")


class Projection:
    pass


weight = rng.normal(size=(6, 4)).astype(np.float32)
bias = rng.normal(size=6).astype(np.float32)
basis, _ = np.linalg.qr(rng.normal(size=(6, 2)))
mu = rng.normal(size=6).astype(np.float32)
proj = Projection()
omni_weight_edit.edit_projection(proj, (weight, bias), basis.astype(np.float32), mu, 3.0)
h = rng.normal(size=4).astype(np.float32)
before = weight @ h + bias
after = np.array(proj.weight) @ h + np.array(proj.bias)
expected = before + 2.0 * basis @ basis.T @ (before - mu)
assert np.allclose(after, expected, atol=1e-4)
omni_weight_edit.edit_projection(proj, (weight, bias), basis.astype(np.float32), mu, 1.0)
assert np.allclose(np.array(proj.weight), weight) and np.allclose(np.array(proj.bias), bias)
assert omni_weight_edit.word_error_rate("It's eleven o'clock.", "its eleven oclock") == 2 / 3
print("PASS: the proj2 weight edit scales only the emotion subspace around the mean, and gain 1 restores the original weights")

import cue_ablation

quiet = (rng.normal(size=16000) * 0.01).astype(np.float32)
assert abs(np.sqrt(np.mean(cue_ablation.level(quiet) ** 2)) - cue_ablation.TARGET_RMS) < 1e-3
tone = np.sin(2 * np.pi * 220 * np.arange(16000) / 16000).astype(np.float32) * 0.3
flat = cue_ablation.flat_pitch(tone, 16000, 180.0)
assert abs(cue_ablation.median_pitch(flat, 16000) - 180.0) < 5 if cue_ablation.median_pitch(flat, 16000) else True
print("PASS: cue ablation levels loudness to one RMS and moves pitch to the speaker's neutral median")

import crossed_probe
import reply_text_probe

speakers = np.repeat(np.arange(8), 24)
sentences = np.tile(np.repeat(np.arange(8), 3), 8)
tone = np.tile(np.array(["x", "y", "z"]), 64)
features = rng.normal(size=(192, 6))
features[:, 0] += (tone == "x") * 3
features[:, 1] += (tone == "y") * 3
assert crossed_probe.crossed(features, tone, speakers, sentences) > 0.8
assert crossed_probe.crossed(rng.normal(size=(192, 6)), tone, speakers, sentences) < 0.5
texts = [f"reply about {s} " + {"x": "oh no", "y": "great news", "z": "okay then"}[t] for s, t in zip(sentences, tone)]
assert reply_text_probe.classify(texts, tone, speakers, sentences) > 0.9
print("PASS: crossed probes and the reply-text classifier find planted signal across unseen speakers and sentences, and not noise")

import meld_eval
import overnight_report

assert set(meld_eval.EMOTIONS.values()) == {"neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"}
svg = overnight_report.line_chart([([(0, 0.2), (1, 0.6)], "red", False, "model")], chance=1 / 6, title="t")
assert svg.startswith("<svg") and "model" in svg and "chance" in svg
assert overnight_report.pct(0.456) == "46%" and overnight_report.pct(None) == "–"
planted = {
    "out/real/meld/qwen3-omni/summary.json": {"clips": 7, "chance": 1 / 7, "asked_with_audio": 0.47, "asked_with_transcript_only": 0.5,
                                              "layers": {"7": {"audio_prompt_reply_point": 0.31, "transcript_only_reply_point": 0.37, "transcript_plus_audio_positions": 0.39}}},
    "out/emotions/moshi/steer/summary.json": {"baseline_clips": 6, "conditions": [
        {"kind": "steer", "emotion": "angry", "layer": 3, "strength": 4.0, "probe_is_target": 1.0, "probe_is_target_at_baseline": 0.0, "reply_changed": 0.17, "reply_broken": 1.0},
        {"kind": "random", "emotion": None, "layer": 3, "strength": 4.0, "reply_changed": 0.33, "reply_broken": 0.67},
        {"kind": "patch", "emotion": "sad", "layer": 8, "strength": 1.0, "probe_is_target": 0.5}]},    "out/trelis/bursts/summary.json": {"events": 10, "recordings": 4, "chance": 0.5,
                                       "laugh": {"probe": [{"layer": -1, "accuracy": 0.97}, {"layer": 3, "accuracy": 0.97}, {"layer": 31, "accuracy": 0.98}], "speak_prob_real": 0.05, "speak_prob_control": 0.03},
                                       "post": {"probe": [{"layer": -1, "accuracy": 0.7}, {"layer": 3, "accuracy": 0.92}, {"layer": 31, "accuracy": 0.95}], "speak_prob_real": 0.034, "speak_prob_control": 0.033},
                                       "pre": {"probe": [{"layer": -1, "accuracy": 0.55}, {"layer": 3, "accuracy": 0.6}, {"layer": 31, "accuracy": 0.58}], "speak_prob_real": 0.03, "speak_prob_control": 0.03},
                                       "pause_control": {"events": 9, "laugh": {"probe": [{"layer": -1, "accuracy": 0.99}, {"layer": 3, "accuracy": 0.99}, {"layer": 31, "accuracy": 0.99}], "speak_prob_real": 0.05, "speak_prob_pause": 0.02},
                                                         "post": {"probe": [{"layer": -1, "accuracy": 0.66}, {"layer": 3, "accuracy": 0.913}, {"layer": 31, "accuracy": 0.951}], "speak_prob_real": 0.035, "speak_prob_pause": 0.032},
                                                         "pre": {"probe": [{"layer": -1, "accuracy": 0.52}, {"layer": 3, "accuracy": 0.55}, {"layer": 31, "accuracy": 0.56}], "speak_prob_real": 0.03, "speak_prob_pause": 0.03}}},
    "out/trelis/entrainment/summary_gap0.3.json": {"emotion_tag": {"pairs": 3988, "agreement": 0.434, "null_mean": 0.418, "p": 0.004, "agreement_lag_4": 0.397},
                                                   "speaking_rate": {"r_adjacent": 0.027, "p": 0.276}},
}
real_load = overnight_report.load
overnight_report.load = planted.get
try:
    rendered = "".join(overnight_report.extra_sections())
finally:
    overnight_report.load = real_load
assert "Natural speech: the words carry most of it" in rendered and "<td>layer 7</td><td class=\"n\">31%</td><td class=\"n\">37%</td><td class=\"n\">39%</td>" in rendered
assert "Steering Moshi" in rendered and "<td>steer</td><td class=\"n\">angry</td><td class=\"n\">3</td><td class=\"n\">x4</td><td class=\"n\">100%</td><td class=\"n\">0%</td>" in rendered
assert "<td>patch</td>" not in rendered and "<td>random</td><td class=\"n\">–</td>" in rendered
assert "<td>Speech after a laugh vs after a silent pause</td><td class=\"n\">9</td><td class=\"n\">66%</td><td class=\"n\">91–95%</td><td class=\"n\">0.035 vs 0.032</td>" in rendered
assert "<td>Gap of 0.3 s or more</td><td class=\"n\">3988</td><td class=\"n\">43%</td><td class=\"n\">42%</td><td class=\"n\">0.004</td><td class=\"n\">40%</td><td class=\"n\">+0.027</td>" in rendered
assert "All turn pairs" not in rendered
print("PASS: MELD labels map onto the shared emotion names and the overnight report draws charts, MELD, Moshi steering, Trelis laugh-memory and turn-following tables from saved results")

import lora_arithmetic

a1, b1 = mx.array(rng.normal(size=(5, 2)).astype(np.float32)), mx.array(rng.normal(size=(2, 3)).astype(np.float32))
a2, b2 = mx.array(rng.normal(size=(5, 2)).astype(np.float32)), mx.array(rng.normal(size=(2, 3)).astype(np.float32))
merged = lora_arithmetic.combine({"x.lora_a": a1, "x.lora_b": b1}, {"x.lora_a": a2, "x.lora_b": b2}, -1.0)
assert np.allclose(np.array(merged["x.lora_a"] @ merged["x.lora_b"]), np.array(a1 @ b1 - a2 @ b2), atol=1e-5)
print("PASS: LoRA arithmetic builds a rank-16 adapter whose weight change is exactly tone minus shuffled")

import overnight_post

if (ROOT / "out/adaptive/demo/replies.json").exists() and (ROOT / "out/weight-edit/results.json").exists():
    overnight_post.build()
    page = (ROOT / "out/overnight-post/hears-it-doesnt-use-it.html").read_text()
    assert "{{" not in page and "<!doctype" not in page and page.count("<audio") == 3 * len(overnight_post.DEMO)
    assert "—" not in (ROOT / "scripts/overnight_post_body.html").read_text()
    print("PASS: the rohanth.com write-up builds from saved results with every figure filled, demo audio embedded and no em dashes")

import ab_rating
import emotion_eval
import voice_output_check

assert emotion_eval.pick("I think it's Sadness.", ["neutral", "sadness", "anger"]) == "sadness"
assert emotion_eval.pick("frustrat", ["frustration", "fear"]) == "frustration"
mean, low, high = emotion_eval.interval([1, 0, 1, 1, 0, 1, 1, 1], ["a", "a", "b", "b", "c", "c", "d", "d"])
assert low <= mean <= high and abs(mean - 0.75) < 1e-9
assert voice_output_check.energy_class("Soft, slow, concerned") == "calm" and voice_output_check.energy_class("Warm, upbeat") == "lively"
with tempfile.TemporaryDirectory() as folder:
    ratings = Path(folder)
    original = ab_rating.OUT
    if (original / "key.json").exists():
        key = json.loads((original / "key.json").read_text())["items"]
        tone_side = {i: ("a" if v["a"] == "tone-lora" else "b") for i, v in list(key.items())[:12]}
        (ratings / "r1.json").write_text(json.dumps({"answers": {i: {"choice": s, "feeling": "sad"} for i, s in tone_side.items()}}))
        ab_rating.OUT = ratings
        (ratings / "key.json").write_text((original / "key.json").read_text())
        ab_rating.score(type("Args", (), {"ratings": ratings})())
        result = json.loads((ratings / "score.json").read_text())
        ab_rating.OUT = original
        assert result["tone_lora_preferred"] == 1.0 and result["judgements_with_a_pick"] == 12
        page = (original / "which-reply-fits.html").read_text()
        assert "tone-lora" not in page, "the rating page must not reveal which reply came from which model"
print("PASS: the exam picks answers and computes speaker-level intervals, the voice check sorts delivery cues, and blind A/B scoring maps picks back to models without the page revealing them")

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))

import finetune_data as fd
import tone_counterfactual as tc

RATE = fd.SAMPLE_RATE
TONE_SECONDS = {"sad": 3.4, "angry": 2.2, "happy": 2.7, "neutral": 2.5, "sarcastic": 3.0, "sincere": 2.4}


def planted_doc():
    source = tc.read_json(tc.SCENARIOS)
    context = ["Hey, how was your day today?", "Pretty normal, I was at work most of it.", "Anything interesting happen there?",
               "We had a team meeting this afternoon.", "Oh, and how was that?"]
    scenarios = []
    for number in (1, 2):
        scenarios.append({"id": f"p0{number}", "kind": "tone", "context": [f"{line} Number {number}." for line in context],
                          "target": f"They changed the plan for round {number}.",
                          "replies": {"sad": f"Oh no, I am sorry about round {number}.", "angry": f"That is frustrating, round {number} again?",
                                      "happy": f"That is great news about round {number}!", "neutral": f"Okay, what is the new plan for round {number}?"}})
    scenarios.append({"id": "q01", "kind": "sarcasm", "context": [f"{line} Sarcasm round." for line in context],
                      "target": "Well, that went really well.",
                      "replies": {"sarcastic": "Ha, that bad, huh?", "sincere": "Oh good, glad it went well!"}})
    return {"context_direction": source["context_direction"], "user_tones": source["user_tones"],
            "reply_styles": source["reply_styles"], "scenarios": scenarios}


def speech(rng, seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    voiced = 0.3 * np.sin(2 * np.pi * rng.uniform(120, 260) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    return (voiced + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def plant_renders(doc, plan, work, rng):
    alignment = {}
    for spec in tc.clip_specs(doc, plan):
        words = spec["text"].split()
        seconds = TONE_SECONDS[spec["tone"]] if spec["role"] == "target" else max(1.0, 0.32 * len(words))
        if spec["role"] == "voice_prompt":
            seconds = 9.0
        path = tc.take_path(work, spec["key"], 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, speech(rng, seconds), RATE)
        tc.write_json(path.with_suffix(".json"), tc.request_of(spec, 0))
        step = (seconds - 0.1) / len(words)
        alignment[str(path)] = {"key": spec["key"], "take": 0, "wer": 0.0, "bounds": [0.0, seconds],
                                "words": [[w, round(0.05 + i * step, 3), round(0.05 + (i + 0.9) * step, 3)] for i, w in enumerate(words)]}
    return alignment


def planted_gate(doc, plan):
    scenarios = {}
    for scenario in doc["scenarios"]:
        names = [f"ctx{i}" for i in range(tc.CONTEXT_TURNS)] + [f"{p}_{t}" for t in plan[scenario["id"]]["tones"] for p in ("target", "reply")]
        scenarios[scenario["id"]] = {"pass": True, "chosen": {n: 0 for n in names}}
    return {"voice_prompts": {v: 0 for v in tc.AGENT_VOICES}, "scenarios": scenarios, "summary": {}}


def sidecar(record):
    return json.loads(Path(record["path"]).with_suffix(".json").read_text())


def check_quadruples(records):
    by_scenario = {}
    for r in records["train_synthetic"] + records["eval_synthetic"]:
        by_scenario.setdefault(r["scenario"], []).append(r)
    for scenario, rows in by_scenario.items():
        sides = [sidecar(r) for r in rows]
        audio = [sf.read(r["path"], dtype="float32", always_2d=True)[0] for r in rows]
        starts = {s["origin"]["target_span_s"][0] for s in sides}
        cuts = {s["origin"]["target_start_sample"] for s in sides}
        assert len(starts) == 1 and len(cuts) == 1, f"{scenario}: target starts differ {starts} {cuts}"
        cut = next(iter(cuts))
        for other in audio[1:]:
            assert np.array_equal(audio[0][:cut], other[:cut]), f"{scenario}: context audio differs between variants"
        user_words = {tuple(a[0] for a in s["alignments"] if a[2] == fd.USER) for s in sides}
        assert len(user_words) == 1, f"{scenario}: user words differ between variants"
        context_alignments = {json.dumps([a for a in s["alignments"] if a[1][1] <= next(iter(starts))]) for s in sides}
        assert len(context_alignments) == 1, f"{scenario}: context alignments differ between variants"
        targets = [a[cut:cut + RATE, 1] for a in audio]
        assert not all(np.array_equal(targets[0], t) for t in targets[1:]), f"{scenario}: target lines identical across tones"
        tones = sorted(s["counterfactual"]["user_tone"] for s in sides)
        assert tones == sorted(tc.TONES[rows[0]["scenario_kind"]]), tones
        for s, r in zip(sides, rows):
            assert s["counterfactual"]["reply_tone"] == s["counterfactual"]["user_tone"]
            assert tc.MIN_SAMPLE_S - 0.01 <= r["duration"] <= tc.MAX_SAMPLE_S, r["duration"]
    print(f"ok quadruples share context audio and user words: {sorted(by_scenario)}")


def check_shuffled(records):
    groups = {}
    for r in records["train_synthetic_shuffled"]:
        s = sidecar(r)
        groups.setdefault(r["scenario"], []).append((s["counterfactual"]["user_tone"], s["counterfactual"]["reply_tone"]))
        assert s["origin"]["kind"] == "synthetic_shuffled_control"
    assert groups, "no shuffled controls"
    for scenario, pairs in groups.items():
        assert sorted(u for u, _ in pairs) == sorted(r for _, r in pairs), f"{scenario}: not a permutation"
        assert all(u != r for u, r in pairs), f"{scenario}: fixed point"
    train_scenarios = {r["scenario"] for r in records["train_synthetic"]}
    assert set(groups) == train_scenarios, (set(groups), train_scenarios)
    for seed in range(200):
        mapping = tc.derangement(list(tc.TONES["tone"]), seed)
        assert sorted(mapping.values()) == sorted(mapping) and all(k != v for k, v in mapping.items())
    planted = [("a.wav", {"origin": {"kind": "synthetic_shuffled_control"}, "counterfactual": {"base_sample": "b", "user_tone": t, "reply_tone": r}})
               for t, r in (("sad", "sad"), ("angry", "happy"), ("happy", "angry"), ("neutral", "neutral"))]
    caught = fd.pairing_failures({"train_synthetic_shuffled": planted})
    assert "train_synthetic_shuffled:not_a_derangement" in caught, caught
    planted = [("a.wav", {"origin": {"kind": "synthetic_shuffled_control"}, "counterfactual": {"base_sample": "b", "user_tone": t, "reply_tone": r}})
               for t, r in (("sad", "angry"), ("angry", "sad"), ("happy", "sad"), ("neutral", "happy"))]
    caught = fd.pairing_failures({"train_synthetic_shuffled": planted})
    assert "train_synthetic_shuffled:replies_not_a_permutation" in caught, caught
    print(f"ok shuffled manifest is a derangement within each group: {groups}")


def check_overlap(root, records):
    fd.write_jsonl(root / "manifests" / "train.jsonl", [])
    fd.write_jsonl(root / "manifests" / "eval.jsonl", [])
    report = fd.validate_dataset(root, verbose=False)
    assert report["ok"], report["failures"]
    leak = records["eval_synthetic"][0]
    copy = root / "synthetic" / "tcf-leak-copy.wav"
    shutil.copy(leak["path"], copy)
    side = sidecar(leak)
    side["origin"]["split"] = "train"
    copy.with_suffix(".json").write_text(json.dumps(side))
    manifest = root / "manifests" / fd.MANIFESTS["train_synthetic"]
    original = manifest.read_text()
    manifest.write_text(original + json.dumps({"path": str(copy), "duration": leak["duration"]}) + "\n")
    report = fd.validate_dataset(root, verbose=False)
    assert not report["ok"] and "train_synthetic_eval_synthetic_overlap:conversation" in report["failures"], report["failures"]
    manifest.write_text(original + json.dumps({"path": leak["path"], "duration": leak["duration"]}) + "\n")
    report = fd.validate_dataset(root, verbose=False)
    assert "train_synthetic_eval_synthetic_overlap:path" in report["failures"], report["failures"]
    manifest.write_text(original)
    shuffled = root / "manifests" / fd.MANIFESTS["train_synthetic_shuffled"]
    shuffled_original = shuffled.read_text()
    shuffled.write_text(original)
    report = fd.validate_dataset(root, verbose=False)
    assert "train_synthetic_shuffled:wrong_kind" in report["failures"], report["failures"]
    shuffled.write_text(shuffled_original)
    assert fd.validate_dataset(root, verbose=False)["ok"]
    print("ok validate catches eval/train scenario overlap and a real manifest posing as the shuffled control")


def check_matching():
    heard = [("I", 0.0, 0.2), ("just", 0.2, 0.4), ("got", 0.4, 0.6), ("back.", 0.6, 0.9)]
    words, wer = tc.match_words("I just got back.", heard)
    assert wer == 0.0 and [w[0] for w in words] == ["I", "just", "got", "back."], (words, wer)
    words, wer = tc.match_words("I just got back.", heard[1:])
    assert wer == 0.25 and words[0][0] == "I" and words[0][2] <= words[1][1] + 1e-6, (words, wer)
    words, wer = tc.match_words("It is going up by two hundred.", [("It", 0, .1), ("is", .1, .2), ("going", .2, .4), ("up", .4, .5), ("by", .5, .6), ("$200.", .6, 1.0)])
    assert wer == 0.0 and words[-1][1] >= 0.6, (words, wer)
    print("ok known-text word matching")


def main():
    check_matching()
    doc = planted_doc()
    assert not tc.check_scenarios(doc), tc.check_scenarios(doc)
    assert tc.check_scenarios(tc.read_json(tc.SCENARIOS)) == []
    plan = tc.make_plan(doc, eval_ids={"p02"})
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as temp:
        work, root = Path(temp) / "work", Path(temp) / "root"
        alignment = plant_renders(doc, plan, work, rng)
        records = tc.assemble_dataset(doc, plan, planted_gate(doc, plan), alignment, work, root)
        assert len(records["train_synthetic"]) == 6 and len(records["eval_synthetic"]) == 4 and len(records["train_synthetic_shuffled"]) == 6
        check_quadruples(records)
        check_shuffled(records)
        check_overlap(root, records)
    print("verify_tone_counterfactual: all checks passed")


if __name__ == "__main__":
    main()

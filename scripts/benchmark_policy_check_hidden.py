from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
from benchmark_policy_check import Evaluation, eligible, paired_ap, shuffle_report
from benchmark_policy_check_asr import condition, pcm
from benchmark_policy_check_pairs import all_pairs
from benchmark_policy_check_whisper import RESULTS as WHISPER
from benchmark_policy_check_whisper import sample
from benchmark_policy_planner import decisions, ranking
from calibrate_policy_check import CALIBRATION
from policy_ami import CHECKPOINT, templates
from policy_cases import planner_compounds, planner_controls
from policy_check_ami import entries, frame_path, observations
from policy_check_data import DATA, DEST, digest, read_split
from policy_check_hidden import (
    CACHE,
    ENCODERS,
    INDICES,
    ROOT,
    FrozenCache,
    cpu,
    exposure,
    segments,
)
from policy_check_projection import SCENE, training, write
from policy_metrics import check_reply
from threadpoolctl import threadpool_limits
from train_policy_check import ARTIFACT
from train_policy_planner import BLOCKED
from v6_conversations import BASE, file_for, inventory

from inkling_duplex.policy_check import CheckPlanner, contour, question_form
from inkling_duplex.policy_check_hidden import EndProjection, HiddenCheckPlanner

FOLDER = Path("experiments/policy")
FREEZE = FOLDER / "check_hidden_train.json"
BASELINES = {"sbc": ARTIFACT, "ami": FOLDER / "check_scene.json"}
SPLITS = ("other", "test", "whisper", "natural", "scene_validation", "scene_test", "scene_function")


def membership(split):
    if split in ("train", "test", "other", "whisper"):
        name = "test" if split == "whisper" else split
        records = json.loads((DEST / f"{name}_inputs.json").read_text())["entries"]
        return [r | {"source": "sbc"} for r in records]
    return entries(split)


def check_audio(groups):
    known = {file_for(r).stem: file_for(r) for r in inventory()[0]}
    actual = {}
    for folder in INDICES:
        index = json.loads((ROOT / folder / "shards/ssl.json").read_text())
        for key, record in index["records"].items():
            if key not in actual:
                actual[key] = digest(known[key])
            if actual[key] != record["sha256"]:
                raise ValueError("Local audio differs from the frozen pretraining index")
    training = set(actual.values())
    held = set()
    for split, rows in groups.items():
        if split == "other":
            continue
        for row in rows:
            folder = BASE if row["source"] == "ami" else BASE / row["source"]
            path = file_for(row | {"folder": str(folder)})
            if path.stem in actual:
                continue
            sha = digest(path)
            if sha in training or sha in held:
                raise ValueError("Duplicated held audio under different recording IDs")
            held.add(sha)
    return {
        "unique_pretraining_wavs": len(training),
        "disjoint_held_wavs": len(held),
        "other": "archive speaker and meeting IDs",
    }


def freeze():
    protocol = {
        "labels": {
            "sbc": "SBCSAE appeal contour",
            "ami": "AMI NXT terminal question mark versus period",
            "scene_function": "AMI NXT Elicit-Inform (5) versus Inform (4) without punctuation",
        },
        "selection": "highest grouped training AP of the combined readout under the baseline false-hint budget",
        "primary": ["other", "scene_test"],
        "splits": list(SPLITS),
        "encoders": {},
        "models": {},
    }
    supervised = membership("train") + membership("scene_train")
    groups = {s: membership(s) for s in ("other", "test", "scene_validation", "scene_test", "natural")}
    protocol["audio_audit"] = check_audio(groups)
    for sample_set in groups.values():
        if set(exposure(sample_set, supervised).values()) != {"unseen"}:
            raise ValueError("Supervised train and evaluation speakers overlap")
    excluded = set()
    for name in ENCODERS:
        cache = FrozenCache(name)
        seen = {s: exposure(group, cache.training) for s, group in groups.items()}
        for split, labels in seen.items():
            if split != "natural" and set(labels.values()) != {"unseen"}:
                raise ValueError("Unexpected pretraining overlap with held recordings or speakers")
        excluded.update(k for k, label in seen["natural"].items() if label != "unseen")
        protocol["encoders"][name] = cache.info | {
            "exposure": {s: dict(Counter(values.values())) for s, values in seen.items()},
            "supervised_training_exposure": {
                split: dict(Counter(exposure(membership(split), cache.training).values()))
                for split in ("train", "scene_train")
            },
            "natural": seen["natural"],
        }
    protocol["common_unseen_natural"] = sorted(
        r["meeting"] for r in groups["natural"] if r["meeting"] not in excluded
    )
    for domain, destination in BASELINES.items():
        rows, source, _, selection = training(domain)
        if source == SCENE:
            shutil.copyfile(source, destination)
        trials = {}
        for name in ENCODERS:
            path = CACHE / domain / f"{name}.json"
            model = json.loads(path.read_text())
            if (
                model["train_sha256"] != selection["train_sha256"]
                or model["baseline_sha256"] != digest(source)
                or model["encoder_sha256"] != protocol["encoders"][name]["encoder_sha256"]
            ):
                raise ValueError("Experiment inputs differ across conditions")
            trials[name] = model["oof"] | {"sha256": digest(path)}
        winner = max(
            (name for name in ENCODERS if name != "random"),
            key=lambda k: trials[k]["combined"]["average_precision"],
        )
        shutil.copyfile(CACHE / domain / f"{winner}.json", FOLDER / f"check_hidden_{domain}.json")
        protocol["models"][domain] = {
            "trials": trials,
            "selected": winner,
            "train_sha256": selection["train_sha256"],
            "baseline_sha256": digest(source),
            "training_rows": len(rows),
            "training_meetings": len({r["meeting"] for r in rows}),
            "training_groups": len({r["team"] for r in rows}),
        }
        print(domain, winner, trials[winner]["combined"], flush=True)
    write(FREEZE, protocol)


def whisper_rows():
    import torch

    from adaptive_s2s.causal_prosody import (
        CausalProsodyAnalyzer,
        extract_causal_frames,
        load_causal_student,
    )

    reference = json.loads(WHISPER.read_text())
    data, meta = read_split(DEST, "test")
    selected = sample(data)
    if meta["sha256"] != reference["input_sha256"]:
        raise ValueError("Whisper held set changed")
    decoded, samples = {}, []
    for meeting, members in groupby(selected, key=lambda r: r["meeting"]):
        records = list(members)
        path = DEST / "whisper" / f"{meeting}.json"
        if digest(path) != reference["transcript_cache_sha256"][meeting]:
            raise ValueError("Changed ASR cache")
        cached = json.loads(path.read_text())
        audio = DATA / "audio" / f"{meeting}.wav"
        intervals = [[r["start"], r["end"]] for r in records]
        if cached["source"]["intervals"] != intervals or digest(audio) != cached["source"]["pcm"]:
            raise ValueError("Whisper intervals or PCM changed")
        decoded.update((r["key"], w) for r, w in zip(records, cached["words"], strict=True))
        samples.extend(pcm(audio, intervals))
    rows, stats = condition(selected, decoded)
    if stats != reference["asr"]:
        raise ValueError("Recognition statistics changed")
    student, quantiles, sha = load_causal_student(CHECKPOINT)
    if sha != reference["v5_sha256"]:
        raise ValueError("Wrong evidence checkpoint")
    blocks = []
    with torch.inference_mode():
        for r, x in zip(rows, samples, strict=True):
            frames = extract_causal_frames(x)[0]
            blocks.append(frames)
            if r["active"]:
                state = CausalProsodyAnalyzer(student, quantiles).analyze(x, r["text"]).spans[-1]
                r["evidence"] = state.evidence
                if state.evidence == "good":
                    r["voice"] = contour(frames)
    return rows, blocks


def inputs(split):
    if split == "whisper":
        rows, wave = whisper_rows()

        def source():
            start = 0
            for _, records in groupby(rows, key=lambda r: r["meeting"]):
                group = list(records)
                yield group, wave[start : start + len(group)]
                start += len(group)

        return rows, source, digest(WHISPER)
    if split in ("other", "test"):
        rows, meta = read_split(DEST, split)
        path = DEST / "other" if split == "other" else DATA / "causal"
    elif split in SPLITS:
        rows, meta = observations(split)
        path = frame_path(split)
    else:
        raise ValueError("Use only held splits")
    return rows, lambda: segments(rows, path), meta["sha256"]


def readout(domain, name, spec, *, conservative=False):
    source = BASELINES[domain]
    path = (
        FOLDER / f"check_hidden_{domain}.json"
        if name == spec["selected"]
        else CACHE / domain / f"{name}.json"
    )
    if digest(source) != spec["baseline_sha256"] or digest(path) != spec["trials"][name]["sha256"]:
        raise ValueError("Frozen policy changed")
    if name != "random":
        return HiddenCheckPlanner.from_file(
            path, encoder=ROOT / ENCODERS[name], baseline=source, conservative=conservative
        )
    data = json.loads(path.read_text())
    return HiddenCheckPlanner(
        CheckPlanner.from_file(source), EndProjection(**data["standalone"]), EndProjection(**data["combined"])
    )


def control_report(planner, hidden, frames):
    passed = 0
    cases = [*planner_controls(), *planner_compounds()]
    for case in cases:
        history = [message for _, message in case.history]
        expected = planner.base.plan(case.text, mode="none", history=history)
        for x in (None, frames):
            actual = planner.plan(case.text, hidden, frames=x, history=history, evidence="good")
            if expected != actual or actual.action == "answer_check":
                raise ValueError("A protected instruction or factual response changed")
        if expected.direct_reply:
            if not check_reply(case, expected.direct_reply):
                raise ValueError("Incorrect direct reply")
            passed += 1
    return {"n": len(cases), "direct_pass": passed, "generation_pending": len(cases) - passed, "changed": 0}


def baseline_scores(rows, active, domain, spec):
    base = CheckPlanner.from_file(BASELINES[domain])
    words = np.array([base.score(r["text"]) for r in rows])
    marked = np.array(["?" in r["text"] for r in rows])
    if np.any(active & marked):
        raise ValueError("Explicit question bypass failed")
    words[~active] = BLOCKED
    words[marked] = -BLOCKED
    usable = active & np.array([bool(r["voice"]) for r in rows])
    pitch = np.array([base.voice(r["voice"]) for r in rows]) * usable
    low = spec["trials"][spec["selected"]]["lower_budget"]
    values = {
        "text": words,
        "contour": words + base.strength * pitch,
        "limited_contour": words + base.strength * pitch + low["contour"]["offset"] * usable,
    }
    if domain == "sbc":
        values["balanced"] = words + json.loads(CALIBRATION.read_text())["strength"] * pitch
    return base.threshold, pitch, usable, values


def audit(planner, low, row, hidden, frames, expected):
    text = row["text"]
    lexical = planner.base.plan(text, mode="text")
    if (
        planner.plan(text, hidden, frames=frames, evidence="weak") != lexical
        or planner.plan(text, evidence="good") != lexical
    ):
        raise ValueError("Missing or weak evidence changed a reply")
    quality = row.get("evidence", "good")
    if not row.get("active", True):
        quality = "weak"
    for branch, model, x in (
        ("standalone", planner, None),
        ("combined", planner, frames),
        ("limited", low, frames),
    ):
        actual = model.plan(text, hidden, frames=x, evidence=quality)
        if (actual.action == "answer_check") != expected[branch]:
            raise ValueError(f"Cached and live decisions disagree for {row['key']} in {branch}")
        if quality != "good" and actual != lexical:
            raise ValueError("Invalid evidence escaped the acoustic gate")


def stream_error(runtime, planner, row, ticks, frames):
    path = DATA / "audio" / f"{row['meeting']}.wav"
    samples = next(pcm(path, [(row["start"], row["end"])]))
    stream = runtime.stream()
    stream.push(samples[: stream.tick_samples])
    stream.complete(samples)
    online = np.concatenate([np.asarray(t)[0] for t in stream.segments])
    np.testing.assert_allclose(online, ticks, atol=2e-4, rtol=1e-4)
    for x in (None, frames):
        cached = planner.plan(row["text"], ticks, frames=x, evidence="good")
        live = planner.plan(row["text"], stream.segments, frames=x, evidence="good")
        if live != cached:
            raise ValueError("Stream and batch plans disagree")
    return float(np.max(np.abs(online - ticks)))


def predictions(domain, rows, source, active, protocol):
    spec = protocol["models"][domain]
    threshold, pitch, usable, scores = baseline_scores(rows, active, domain, spec)
    good = active & np.array([r.get("evidence", "good") == "good" for r in rows])
    if np.any(usable & ~good):
        raise ValueError("Invalid evidence passed the contour gate")
    words = scores["text"]
    replay = set()
    errors = []
    if "protected_reference" in rows[0]:
        keys = [row["key"] for row in rows if row["active"]]
        replay = set(sorted(keys, key=lambda k: hashlib.sha256(k.encode()).digest())[:64])
    for name, trial in spec["trials"].items():
        cache = FrozenCache(name)
        if cache.info["encoder_sha256"] != protocol["encoders"][name]["encoder_sha256"]:
            raise ValueError("Frozen encoder changed")
        planner = readout(domain, name, spec)
        selected = name == spec["selected"]
        if selected:
            conservative = readout(domain, name, spec, conservative=True)
            if replay:
                from adaptive_s2s.affect_runtime import AffectRuntime

                runtime = AffectRuntime.load(ROOT / ENCODERS[name])
        voice, both = np.zeros(len(rows)), np.zeros(len(rows))
        best = -np.inf
        start = 0
        for records, frames in source():
            h = cache.steps(frames)
            ends = np.stack([ticks[-1] for ticks in h])
            sl = slice(start, start + len(h))
            raw = ends @ planner.standalone.direction + planner.standalone.bias
            combined = (
                ends @ planner.combined.direction
                + planner.combined.bias
                + planner.combined.contour_weight * pitch[sl]
            )
            voice[sl] = good[sl] * raw
            both[sl] = usable[sl] * combined
            if selected:
                offset = trial["lower_budget"]["combined"]["offset"]
                for i, (r, ticks, x) in enumerate(zip(records, h, frames, strict=True)):
                    j = start + i
                    if r["key"] != rows[j]["key"]:
                        raise ValueError("Changed utterance order")
                    actions = {
                        "standalone": words[j] + voice[j],
                        "combined": words[j] + both[j],
                        "limited": words[j] + both[j] + offset * usable[j],
                    }
                    audit(
                        planner,
                        conservative,
                        r,
                        ticks,
                        x,
                        {k: bool(active[j] and score >= threshold) for k, score in actions.items()},
                    )
                    if r["key"] in replay:
                        errors.append(stream_error(runtime, planner, r, ticks, x))
                    if usable[j] and both[j] > best:
                        best, signal = both[j], (ticks.copy(), x.copy())
            start += len(h)
        if start != len(rows):
            raise ValueError("Incomplete frozen inference")
        scores[name + "_standalone"] = words + voice
        scores[name + "_combined"] = words + both
        if name == "code67":
            scores["code67_fixed_contour"] = words + planner.combined.contour_weight * pitch
        if selected:
            if not np.isfinite(best):
                raise ValueError("No usable speech to check protected controls")
            controls = control_report(planner, *signal)
            scores["fixed_contour"] = words + planner.combined.contour_weight * pitch
            scores["limited"] = words + both + usable * trial["lower_budget"]["combined"]["offset"]
            scores["limited_standalone"] = (
                words + voice + good * trial["lower_budget"]["standalone"]["offset"]
            )
        del cache
    if replay:
        if len(errors) != len(replay):
            raise ValueError("Incomplete live replay")
        controls["pcm_stream"] = {"clips": len(errors), "max_step_error": max(errors), "changed_plans": 0}
    return scores, threshold, controls


def count_actions(y, reference, candidate):
    gained, lost = candidate & ~reference, ~candidate & reference
    return {
        "changed": int((gained | lost).sum()),
        "positive_added": int(y[gained].sum()),
        "negative_added": int((1 - y[gained]).sum()),
        "positive_removed": int(y[lost].sum()),
        "negative_removed": int((1 - y[lost]).sum()),
    }


def assessment(rows, scores, active, threshold, selected, seen, *, controls=True):
    y = np.array([r["target"] for r in rows])
    metrics = {}
    for label, z in scores.items():
        hard = decisions(y, z >= threshold)
        metrics[label] = ranking(y, z) | {k: hard[k] for k in ("tp", "fp", "fn", "tn")}
    full, standalone = selected + "_combined", selected + "_standalone"
    contrast = [
        ("text", standalone),
        ("text", full),
        ("text", "limited"),
        ("contour", full),
        ("contour", "code67_combined"),
        ("code23_combined", "code67_combined"),
        ("code67_combined", full),
        ("random_combined", full),
        ("limited_contour", "limited"),
    ]
    if "balanced" in scores:
        contrast.append(("text", "balanced"))
        contrast.append(("balanced", "limited"))
    comparisons = {}
    for old, new in contrast:
        a, b = scores[old], scores[new]
        comparisons[new + "_vs_" + old] = paired_ap(rows, y, a, b) | count_actions(
            y, a >= threshold, b >= threshold
        )
    result = {
        "n": len(rows),
        "positive": int(y.sum()),
        "groups": len({r["team"] for r in rows}),
        "spoken_hints_eligible": int(active.sum()),
        "metrics": metrics,
        "comparisons": comparisons,
    }
    if not controls:
        return result
    text = scores["text"]
    novel = active & np.array(
        [seen.isdisjoint(templates(r["text"])) and not question_form(r["text"]) for r in rows]
    )
    if np.unique(y[novel]).size == 2:
        result["novel_without_question_opener"] = {
            "n": int(novel.sum()),
            "positive": int(y[novel].sum()),
            "ap": {
                name: ranking(y[novel], scores[name][novel])["ap"]
                for name in ("text", "contour", standalone, full)
            },
        }

    def view(label, reference=text):
        return Evaluation(rows, y, reference, scores[label] - reference, threshold, threshold).subset(active)

    result["identical_words_same_speaker"] = {
        name: all_pairs(view(name))
        for name in ("contour", standalone, full, "code67_standalone", "code67_combined")
    }
    result["matched_duration_shuffle"] = {
        "all_audio": shuffle_report(view(full), match_duration=True),
        "hidden_only_pitch_held": shuffle_report(view(full, scores["fixed_contour"]), match_duration=True),
        "code67_only_pitch_held": shuffle_report(
            view("code67_combined", scores["code67_fixed_contour"]), match_duration=True
        ),
    }
    return result


def verify_original(split, metrics):
    if split == "whisper":
        prior = json.loads(WHISPER.read_text())
        expected = {
            "text": prior["original"]["asr_mark_or_text_hint"],
            "contour": prior["original"]["asr_mark_or_fused_hint"],
            "balanced": prior["balanced"]["asr_mark_or_fused_hint"],
        }
    elif split in ("test", "other", "natural"):
        report = json.loads((FOLDER / "check_transfer.json").read_text())
        prior = (
            report["ami_nonscenario_period_or_question"]
            if split == "natural"
            else report["descriptive_replays"]["sbc_" + split]
        )
        expected = {"text": prior["text"], "contour": prior["original"], "balanced": prior["balanced"]}
    else:
        return
    for name, old in expected.items():
        if any(metrics[name][key] != old[key] for key in ("ap", "tp", "fp", "tn", "fn")):
            raise ValueError(f"The {name} baseline no longer matches {split}")


def evaluate_domain(domain, split, rows, source, active, full, protocol):
    selected = protocol["models"][domain]["selected"]
    train_rows, _, _, selection = training(domain)
    if selection["train_sha256"] != protocol["models"][domain]["train_sha256"]:
        raise ValueError("Lexical training inventory changed")
    seen = set().union(*(templates(r["text"]) for r in train_rows))
    del train_rows
    scores, threshold, controls = predictions(domain, rows, source, active, protocol)

    def panel(mask, detailed):
        return assessment(
            [row for r, row in enumerate(rows) if mask[r]],
            {k: z[mask] for k, z in scores.items()},
            active[mask],
            threshold,
            selected,
            seen,
            controls=detailed,
        )

    result = {
        "selected": selected,
        "protected": controls,
        "all": panel(full, split != "natural"),
        "runtime_checked": len(rows),
        "weak_or_missing_changes": 0,
    }
    if domain == "sbc":
        verify_original(split, result["all"]["metrics"])
    if split == "whisper":
        protected = np.array([r["protected_reference"] for r in rows])
        added = {
            k: int(np.sum(protected & active & (z >= threshold) & (scores["text"] < threshold)))
            for k, z in scores.items()
        }
        result["protected_reference"] = {"n": int(protected.sum()), "new_hints": added}
        result["eligible_without_mark"] = panel(active, False)
    if split == "natural":
        held = np.array([r["meeting"] in protocol["common_unseen_natural"] for r in rows])
        result["unseen_recordings_and_people"] = panel(held, True)
        result["pretraining_exposed"] = panel(~held, False)
    print(
        split,
        domain,
        selected,
        result["all"]["comparisons"][selected + "_combined_vs_contour"],
        flush=True,
    )
    return result


def benchmark(split):
    protocol = json.loads(FREEZE.read_text())
    if protocol["splits"] != list(SPLITS):
        raise ValueError("Evaluation design differs from training freeze")
    rows, source, identity = inputs(split)
    active = np.array([r["active"] if split == "whisper" else eligible(r) for r in rows])
    full = np.ones(len(rows), bool) if split == "whisper" else active
    report = {"freeze_sha256": digest(FREEZE), "inputs_sha256": identity, "split": split, "domains": {}}
    for domain in BASELINES if split == "natural" or split.startswith("scene_") else ("sbc",):
        report["domains"][domain] = evaluate_domain(domain, split, rows, source, active, full, protocol)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", *SPLITS))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cpu()
    with threadpool_limits(limits=1):
        if args.stage == "freeze":
            freeze()
        else:
            write(args.out or FOLDER / f"check_hidden_{args.stage}.json", benchmark(args.stage))


if __name__ == "__main__":
    main()

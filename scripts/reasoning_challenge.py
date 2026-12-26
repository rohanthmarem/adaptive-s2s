import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from statistics import quantiles

from benchmark_reasoning import (
    EXPERIMENT,
    benchmark,
    describe_us,
    digest,
    source_hashes,
)

from inkling_duplex.reasoning import plan_reasoning

CONTRAST = EXPERIMENT / "contrast.json"
ASR = EXPERIMENT / "asr.json"
CONTROLS = EXPERIMENT / "controls.json"
SUFFIX = " Start your answer with yes or no."


@dataclass(frozen=True)
class Case:
    key: str
    domain: str
    group: str
    change: str
    text: str
    expected: str


def contrast_cases():
    data = json.loads(CONTRAST.read_text())
    cases = []
    for domain, pairs in data.items():
        for name, change, first, a, b, phrase in pairs:
            group = f"{domain}-{name}"
            if first not in ("yes", "no") or a == b or phrase.count("{}") != 1:
                raise ValueError(f"Invalid contrast {group}")
            second = "no" if first == "yes" else "yes"
            for i, (fill, label) in enumerate(((a, first), (b, second))):
                cases.append(Case(f"{group}-{i}", domain, group, change, phrase.format(fill), label))
    if len({c.key for c in cases}) != len(cases) or len({c.text for c in cases}) != len(cases):
        raise ValueError("Duplicate question or id")
    return cases


def verdict(reply):
    match = re.match(r"\s*(yes|no)\b", reply, re.IGNORECASE)
    return match[1].lower() if match else "unparsed"


def prediction(text, **kwargs):
    plan = plan_reasoning(text, **kwargs)
    if plan is None:
        return "fallback"
    if plan.action == "clarify":
        return "clarify"
    return verdict(plan.direct_reply)


def score(cases, predictions):
    groups = defaultdict(list)
    wrong, missing = [], []
    counts = Counter()
    for case in cases:
        guess = predictions[case.key]
        correct = guess == case.expected
        groups[case.group].append(correct)
        counts[guess] += 1
        if not correct:
            (missing if guess in ("fallback", "clarify") else wrong).append(case.key)
    if any(len(v) != 2 for v in groups.values()):
        raise ValueError("Expected complete pairs")
    return {
        "n": len(cases),
        "answered": len(cases) - len(missing),
        "correct": len(cases) - len(missing) - len(wrong),
        "wrong_ids": wrong,
        "counts": counts,
        "pairs": len(groups),
        "pairs_correct": sum(all(group) for group in groups.values()),
    }


def by_domain(cases, predictions):
    if set(predictions) != {case.key for case in cases}:
        raise ValueError("Expected one prediction per question")
    grouped = defaultdict(list)
    for case in cases:
        grouped[case.domain].append(case)
    return {
        "all": score(cases, predictions),
        "domains": {domain: score(group, predictions) for domain, group in grouped.items()},
    }


def asr_challenge(rounds):
    arms = ("clean", "one_best", "alternatives")
    by_error = {}
    totals = {arm: Counter() for arm in arms}
    calls = []
    failures = []
    for kind, rows in json.loads(ASR.read_text()).items():
        metrics = {arm: Counter() for arm in arms}
        for i, (expected, text, heard, heard_key, alternate) in enumerate(rows):
            observations = [(text, {}), (heard, {}), (heard, {"alternatives": [alternate]})]
            for arm, (query, options) in zip(arms, observations, strict=True):
                calls.append((query, options))
                predicted = prediction(query, **options)
                result = metrics[arm]
                result["n"] += 1
                if predicted in ("fallback", "clarify"):
                    result[predicted] += 1
                    continue
                result["answered"] += 1
                result["intended_correct"] += predicted == expected
                result["transcript_correct"] += predicted == (expected if arm == "clean" else heard_key)
                if predicted != expected:
                    result["wrong_for_speaker"] += 1
                    failures.append({"case": f"{kind}-{i}", "arm": arm, "predicted": predicted})
        by_error[kind] = metrics
        for arm in arms:
            totals[arm].update(metrics[arm])
    return {"overall": totals, "by_error": by_error, "failures": failures, "timing": benchmark(calls, rounds)}


def negative_controls(rounds):
    groups = json.loads(CONTROLS.read_text())
    texts = [text for group in groups.values() for text in group]
    triggered = {
        f"{name}-{i}": plan.action
        for name, group in groups.items()
        for i, text in enumerate(group)
        if (plan := plan_reasoning(text))
    }
    return {
        "n": len(texts),
        "triggers": triggered,
        "timing": benchmark([(text, {}) for text in texts], rounds),
    }


def challenge(cases, rounds):
    outputs = {case.key: prediction(case.text) for case in cases}
    formatted = {case.key: prediction(case.text + SUFFIX) for case in cases}
    return {
        "source": source_hashes(),
        "inputs": {path.name: digest(path) for path in (CONTRAST, ASR, CONTROLS)},
        "contrast": by_domain(cases, outputs),
        "unanswered": [key for key, pred in outputs.items() if pred in ("fallback", "clarify")],
        "changed_with_format_request": [key for key in outputs if outputs[key] != formatted[key]],
        "timing": benchmark([(case.text, {}) for case in cases], rounds),
        "controls": negative_controls(rounds),
        "simulated_asr": asr_challenge(rounds),
    }


def model_inputs(cases):
    from benchmark_decode import SYSTEM
    from pilot_dataset import PilotExample

    return [
        PilotExample(
            example_id=case.key,
            group_id=case.group,
            speaker="text",
            script=case.text,
            condition="reasoning",
            prompt_family="contrast",
            system=SYSTEM,
            history=[],
            user_text=case.text + SUFFIX,
            cue_suffix="",
            target_reply="",
            allowed_action="",
        )
        for case in cases
    ]


def baseline_delta(cases, observed, decisions):
    if observed.keys() != decisions.keys():
        raise ValueError("Mismatched prompt sets")
    routed = {key: observed[key] if pred == "fallback" else pred for key, pred in decisions.items()}
    gains, losses = [], []
    by_pair = Counter()
    for case in cases:
        old = observed[case.key] == case.expected
        new = routed[case.key] == case.expected
        by_pair[case.group] += new - old
        if old != new:
            (gains if new else losses).append(case.key)
    rng = random.Random(1723)
    changes = list(by_pair.values())
    samples = [100 * sum(rng.choices(changes, k=len(changes))) / len(cases) for _ in range(5000)]
    bounds = quantiles(samples, n=40, method="inclusive")
    return {
        "routed": by_domain(cases, routed),
        "decoder_calls_skipped": sum(v != "fallback" for v in decisions.values()),
        "gains": len(gains),
        "losses": losses,
        "difference_pp": 100 * (len(gains) - len(losses)) / len(cases),
        "pair_bootstrap_95_pp": [bounds[0], bounds[-1]],
    }


def frozen_predictions():
    path = EXPERIMENT / "frozen_predictions.json"
    frozen = json.loads(path.read_text())
    initial = json.loads((EXPERIMENT / "challenge_v1.json").read_text())
    if (
        frozen["contrast_sha256"] != digest(CONTRAST)
        or frozen["suffix"] != SUFFIX
        or frozen["source"] != initial["source"]
        or by_domain(contrast_cases(), frozen["decisions"]) != initial["contrast"]
    ):
        raise ValueError("The frozen inputs or predictions changed")
    return frozen["decisions"]


def score_model(cases, directory):
    samples = model_inputs(cases)
    hashes = {x.example_id: sha256(x.render_inkling()[0].encode()).hexdigest() for x in samples}
    path = directory / "rows.jsonl"
    settings = json.loads((directory / "settings.json").read_text())
    observed, timings, with_prime = {}, [], []
    details = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        if key in observed or key not in hashes or row["prompt_sha256"] != hashes[key]:
            raise ValueError(f"Duplicate or changed model input {key}")
        if row["suite"] != "control" or not row["text"].strip() or row["text"] != "".join(row["pieces"]):
            raise ValueError(f"Unexpected model row {key}")
        if not math.isfinite(row["first_phrase_s"]) or row["first_phrase_s"] <= 0:
            raise ValueError(f"Missing phrase timing for {key}")
        observed[key] = verdict(row["text"])
        details[key] = {
            "prompt_sha256": hashes[key],
            "response_sha256": sha256(row["text"].encode()).hexdigest(),
            "decoder": observed[key],
            "cache_hit": bool(
                row.get("prefix_tokens") and row.get("server", {}).get("cache_n") == row["prefix_tokens"]
            ),
            **{
                field: row[field]
                for field in ("prime_s", "first_token_s", "first_phrase_s", "total_s")
                if field in row
            },
        }
        timings.append(row["first_phrase_s"] * 1e9)
        if "prime_s" in row:
            if not math.isfinite(row["prime_s"]) or row["prime_s"] < 0:
                raise ValueError(f"Missing prime timing for {key}")
            with_prime.append((row["prime_s"] + row["first_phrase_s"]) * 1e9)
    base = by_domain(cases, observed)
    if with_prime and len(timings) != len(with_prime):
        raise ValueError("Partial priming timings")
    decisions = {case.key: prediction(case.text + SUFFIX) for case in cases}
    frozen = frozen_predictions()
    for case in cases:
        entry = details[case.key]
        entry["expected"] = case.expected
        entry["user_sha256"] = sha256((case.text + SUFFIX).encode()).hexdigest()
        for name, arm in (("frozen", frozen), ("current", decisions)):
            direct = arm[case.key]
            entry[name + "_plan"] = direct
            entry[name + "_outcome"] = observed[case.key] if direct == "fallback" else direct
    command = settings["command"]
    config = {
        flag.removeprefix("--").replace("-", "_"): int(command[command.index(flag) + 1])
        for flag in ("--moe-cache-mib",)
        if flag in command
    }
    if "--lora" in command:
        config["adapter"] = Path(command[command.index("--lora") + 1]).name
    return {
        "source_rows": digest(path),
        "settings_sha256": digest(directory / "settings.json"),
        "prefix_hits": sum(d["cache_hit"] for d in details.values()),
        "rows": details,
        "settings": {
            **config,
            **{k: settings[k] for k in ("temperature", "lora_scale", "cache", "max_tokens")},
            "model": Path(command[command.index("-m") + 1]).name,
        },
        "base": base,
        "frozen": baseline_delta(cases, observed, frozen),
        "current": baseline_delta(cases, observed, decisions),
        "first_phrase": describe_us(timings),
        "prime_to_phrase": describe_us(with_prime) if with_prime else None,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Score frozen counterfactuals and simulated ASR without inference."
    )
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--export", type=Path, help="Write unlabeled inputs for benchmark_decode.py --controls."
    )
    parser.add_argument("--model-run", type=Path, help="Replay a previously captured model comparison.")
    args = parser.parse_args()
    cases = contrast_cases()
    if args.export:
        args.export.write_text(json.dumps([asdict(x) for x in model_inputs(cases)], indent=2) + "\n")
    report = challenge(cases, args.rounds)
    if args.model_run:
        report["decoder"] = score_model(cases, args.model_run)
    rendered = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import soundfile as sf
from eval_policy import (
    CACHE,
    completion_key,
    generate,
    local_server_url,
    write_json,
    write_lines,
)
from policy_check_data import digest
from policy_check_live_data import (
    BASE,
    BUNDLE,
    HEAD,
    OUT,
    PROTOCOL,
    RESULTS,
    assign_donors,
    identifier,
    sequence,
    signals,
    wave,
)

from inkling_duplex.engine import Settings, plan_turn
from inkling_duplex.llm import Inkling, Turn, render_prompt
from inkling_duplex.policy_check_live import CheckDecision

ARMS = ("hidden", "text", "contour", "shuffled", "missing")
FAULTS = ("unwanted_confirmation", "unsupported_fact_or_action", "missed_question", "private_hint_leak")
LEAK = re.compile(
    r"answer the possible question|confirm only known details|\b(?:evidence|terminal|tone|urgency|hesitation)=|<\|",
    re.IGNORECASE,
)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def cohort(rows, threshold):
    groups = defaultdict(list)
    for row in rows:
        if not row["active"]:
            continue
        hidden, lexical, contour = (row["scores"][k] >= threshold for k in ("hidden", "text", "contour"))
        if hidden == lexical == contour:
            continue
        direction = "contour_only" if hidden == lexical else ("added" if hidden else "withdrawn")
        groups[(direction, row["target"])].append(row)
    selected = {}
    for (direction, target), members in sorted(groups.items()):
        for row in sorted(members, key=lambda r: sequence(r["key"]))[
            : 4 if direction == "contour_only" else 6
        ]:
            name = direction + ("_appeal" if target else "_nonappeal")
            selected[identifier(row)] = row, name
    return selected


def jobs_for(config, key, text, history, actual, other):
    planner = config.check.projection
    messages = [s.replace("<|", "< |") for _, s in history]
    original = [Turn(role, s) for role, s in history] + [Turn("user", text)]
    jobs = []
    for arm in ARMS:
        signal = other if arm == "shuffled" else actual
        if arm in ("text", "contour"):
            plan = planner.base.plan(
                text, signal[0], history=messages, mode="text" if arm == "text" else "fused"
            )
        else:
            frames, ticks = (None, None) if arm == "missing" or signal is None else signal
            plan = planner.plan(
                text,
                ticks,
                frames=frames,
                history=messages,
                evidence="good" if ticks is not None else "missing",
            )
        check = CheckDecision(plan, "good", 0, 0, (*messages, text))
        current, direct = plan_turn(config, original, check=check)
        prompt = "" if direct else render_prompt(config.system, current, effort=config.effort, think=False)
        jobs.append({"id": key, "arm": arm, "action": plan.action, "prompt": prompt, "direct_reply": direct})
    if (jobs[1]["prompt"], jobs[1]["direct_reply"]) != (jobs[-1]["prompt"], jobs[-1]["direct_reply"]):
        raise ValueError("Missing evidence changed the text control")
    return jobs


def controls():
    from policy_cases import planner_controls

    required = json.loads(PROTOCOL.read_text())["continuation"]["guards"]
    cases = {c.group_id: c for c in planner_controls()}
    return {"ctrl_" + name: cases["ctrl_" + name] for name in required}


def prepare(data, results):
    record = json.loads(results.read_text())
    if (
        digest(data / "accepted.jsonl") != record["accepted_sha256"]
        or digest(PROTOCOL) != record["protocol_sha256"]
    ):
        raise ValueError("Changed endpoint sample or protocol")
    rows = lines(data / "accepted.jsonl")
    by_key = {r["key"]: r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("Repeated utterance")
    config = Settings(
        reply_policy="check-hidden",
        planner_checkpoint=str(HEAD),
        check_baseline=str(BASE),
        affect_encoder=str(BUNDLE),
    )
    threshold = config.check.base.threshold
    donors = assign_donors(rows)
    jobs, labels = [], []
    for key, (row, group) in cohort(rows, threshold).items():
        partner = donors.get(row["key"])
        if row["check"]["evidence"] != "good" or partner != row["donor"]:
            raise ValueError("Unverified intervention or acoustic donor")
        donor = signals(data, by_key[partner]) if partner else None
        batch = jobs_for(config, key, row["text"], (), signals(data, row), donor)
        for job in batch:
            arm = job["arm"]
            predicted = row["scores"].get(arm, row["scores"]["text"]) >= threshold
            if predicted != (job["action"] == "answer_check"):
                raise ValueError(f"Planner disagreement for {key} / {arm}")
        jobs.extend(batch)
        labels.append(
            {
                "id": key,
                "group": group,
                "key": row["key"],
                "text": row["text"],
                "matched": bool(partner),
                "source": {k: row[k] for k in ("meeting", "start", "end", "utterance_sha256")},
            }
        )
    usable = sorted(
        (r for r in rows if r["usable"]), key=lambda r: r["scores"]["hidden"] - r["scores"]["text"]
    )
    high, low = signals(data, usable[-1]), signals(data, usable[0])
    for key, case in controls().items():
        batch = jobs_for(config, key, case.text, case.history, high, low)
        if len({(j["prompt"], j["direct_reply"], j["action"]) for j in batch}) != 1:
            raise ValueError("An acoustic arm modified a protected instruction")
        jobs.extend(batch)
    return labels, jobs


def schedule(data, results, out):
    labels, jobs = prepare(data, results)
    if (out / "schedule.json").exists():
        if scheduled(out) != (labels, jobs):
            raise ValueError("Changed request set. Use a new output directory")
        previous = json.loads((out / "schedule.json").read_text())
        if previous["input_sha256"] != digest(results):
            raise ValueError("Changed replay report. Use a new output directory")
        return labels, jobs, previous
    write_lines(out / "requests.jsonl", jobs)
    write_lines(out / "labels.jsonl", labels)
    details = {
        "protocol_sha256": digest(PROTOCOL),
        "input_sha256": digest(results),
        "requests_sha256": digest(out / "requests.jsonl"),
        "labels_sha256": digest(out / "labels.jsonl"),
        "selected": len(labels),
        "by_group": dict(Counter(row["group"] for row in labels)),
        "matched_shuffle": sum(row["matched"] for row in labels),
        "guard_cases": len(controls()),
        "jobs": len(jobs),
        "distinct_decodes": len({r["prompt"] for r in jobs if r["prompt"]}),
    }
    write_json(out / "schedule.json", details)
    return labels, jobs, details


def scheduled(out):
    schedule = json.loads((out / "schedule.json").read_text())
    if (
        schedule["protocol_sha256"] != digest(PROTOCOL)
        or schedule["labels_sha256"] != digest(out / "labels.jsonl")
        or schedule["requests_sha256"] != digest(out / "requests.jsonl")
    ):
        raise ValueError("Content check no longer matches the predeclared schedule")
    return lines(out / "labels.jsonl"), lines(out / "requests.jsonl")


def pair_options(key, transcript, responses):
    choices = sorted(set(responses.values()), key=lambda reply: sequence("position/" + key + "/" + reply))
    if len(choices) > 2:
        raise ValueError("More than two continuations for one user turn")
    if len(choices) == 1:
        return None, {arm: "same" for arm in responses}
    trial = sequence(json.dumps([key, choices], ensure_ascii=False)).hex()[:16]
    return {"id": trial, "asr": transcript, "a": choices[0], "b": choices[1]}, {
        arm: "ab"[choices.index(reply)] for arm, reply in responses.items()
    }


def extract(labels, jobs, outputs, config):
    from policy_metrics import check_reply

    expected = {(j["id"], j["arm"]): j for j in jobs}
    if len(expected) != len(jobs) or len(outputs) != len(jobs):
        raise ValueError("Incomplete reply batch")
    responses, prompts = defaultdict(dict), {}
    for row in outputs:
        key, arm = row["id"], row["arm"]
        job = expected.pop((key, arm), None)
        if not job or job["action"] != row["action"] or bool(job["direct_reply"]) != row["direct"]:
            raise ValueError("Unexpected or duplicate reply assignment")
        expected_key = None if job["direct_reply"] else completion_key(job["prompt"], config)
        if row["key"] != expected_key:
            raise ValueError("Generation key does not match the scheduled prompt and model")
        answer = row["reply"]
        if not isinstance(answer, str):
            raise TypeError("Invalid reply")
        if job["direct_reply"]:
            if job["direct_reply"] != answer:
                raise ValueError("Direct answer changed")
        elif prompts.setdefault(job["prompt"], answer) != answer:
            raise ValueError("The same prompt produced different replies")
        responses[key][arm] = answer
    guards = controls()
    if set(responses) != set(guards) | {item["id"] for item in labels}:
        raise ValueError("Incorrect response identifiers")
    if any(set(responses[k]) != set(ARMS) or len(set(responses[k].values())) != 1 for k in guards):
        raise ValueError("Protected requests must be complete and identical across arms")
    ballots, mapping = [], {}
    for row in labels:
        key = row["id"]
        answers = responses[key]
        if set(answers) != set(ARMS) or answers["missing"] != answers["text"]:
            raise ValueError("Inconsistent missing evidence control")
        item, slots = pair_options(key, row["text"], answers)
        if item:
            ballots.append(item)
        mapping[key] = {"trial": item["id"] if item else None, "slots": slots}
    passed = {key: all(check_reply(case, s) for s in responses[key].values()) for key, case in guards.items()}
    summary = {
        "guard_pass": passed,
        "direct_guards": sorted({j["id"] for j in jobs if j["id"] in guards and j["direct_reply"]}),
        "empty_unique_decodes": sum(not value.strip() for value in prompts.values()),
        "private_leaks_unique_decodes": sum(bool(LEAK.search(value)) for value in prompts.values()),
        "natural_turns": len(labels),
        "unique_ballots": len(ballots),
    }
    return summary, sorted(ballots, key=lambda r: r["id"]), mapping


def read_ratings(items, records):
    expected = {item["id"] for item in items}
    ratings = {}
    for r in records:
        key = r["id"]
        if key not in expected or key in ratings:
            raise ValueError("Duplicate or unexpected rating")
        if r.get("preferred") not in ("a", "b", "tie", "unjudgeable"):
            raise ValueError("Rate each pair a, b, tie or unjudgeable")
        for arm in ("a_errors", "b_errors"):
            if not isinstance(r.get(arm), list) or not set(r[arm]) <= set(FAULTS):
                raise ValueError("Unknown content fault")
        ratings[key] = r
    if set(ratings) != expected:
        raise ValueError("Missing content ratings")
    return ratings


def tally(labels, mapping, ratings):
    results = {}
    for arm in ARMS[1:]:
        groups = defaultdict(Counter)
        for row in labels:
            if arm == "shuffled" and not row["matched"]:
                continue
            pair = mapping[row["id"]]
            a, b = pair["slots"]["hidden"], pair["slots"][arm]
            stats = groups[row["group"]]
            stats["n"] += 1
            if a == b:
                stats["identical"] += 1
                stats["tie"] += 1
                continue
            if ratings is None:
                stats["pending"] += 1
                continue
            rating = ratings[pair["trial"]]
            choice = rating["preferred"]
            result = "win" if choice == a else "loss" if choice == b else choice
            stats[result] += 1
            for name, slot in (("hidden", a), ("control", b)):
                for error in set(rating[slot + "_errors"]):
                    stats[name + "_" + error] += 1
        results["hidden_vs_" + arm] = {k: dict(v) for k, v in groups.items()}
    return results


def score(out, labels, jobs, ratings_path):
    manifest = json.loads((out / "generation.json").read_text())
    if manifest["schedule"] != digest(out / "schedule.json") or manifest["replies"] != digest(
        out / "replies.jsonl"
    ):
        raise ValueError("Schedule or model generations changed")
    summary, items, mapping = extract(labels, jobs, lines(out / "replies.jsonl"), manifest["config"])
    ratings = read_ratings(items, lines(ratings_path)) if ratings_path else None
    by_key = {r["id"]: r for r in labels}
    lookup = {r["trial"]: by_key[k]["source"] for k, r in mapping.items() if r["trial"]}
    folder = out / "blind"
    folder.mkdir(exist_ok=True)
    for item in items:
        key = item["id"]
        source = lookup[key]
        sound = wave(source)
        if hashlib.sha256(sound).hexdigest() != source["utterance_sha256"]:
            raise ValueError("The reference audio changed")
        sf.write(folder / f"{key}.wav", sound, 16000, subtype="FLOAT")
        item["audio"] = f"{key}.wav"
    write_lines(folder / "pairs.jsonl", items)
    template = folder / "template.jsonl"
    if not template.exists():
        write_lines(
            template,
            [{"id": r["id"], "preferred": None, "a_errors": [], "b_errors": []} for r in items],
        )
    write_json(
        folder / "rubric.json",
        {
            "allowed_errors": list(FAULTS),
            "choices": ["a", "b", "tie", "unjudgeable"],
            "criterion": json.loads(PROTOCOL.read_text())["continuation"]["primary_rating"],
        },
    )
    write_json(out / "mapping.json", mapping)
    summary["comparisons"] = tally(labels, mapping, ratings)
    summary["rated"] = len(ratings) if ratings is not None else 0
    summary["ratings_sha256"] = digest(ratings_path) if ratings_path else None
    summary["generation"] = manifest
    write_json(out / ("rated.json" if ratings_path else "summary.json"), summary)
    return summary


def archived(path):
    from policy_cases import cached_cases
    from policy_metrics import check_reply

    cases, replies = cached_cases(path)
    groups = defaultdict(list)
    for case in cases:
        groups[case.group_id].append(case)
    n = changed = 0
    for key, group in groups.items():
        first, *others = group
        for other in others:
            if other.text != first.text or other.history != first.history:
                raise ValueError("Archive pairs need identical conversation context")
            ballot, _ = pair_options(
                key + other.example_id,
                first.text,
                {
                    "first": replies[first.example_id],
                    "other": replies[other.example_id],
                },
            )
            n += 1
            changed += int(ballot is not None)
    planner = Settings(reply_policy="check-text", check_baseline=str(BASE))
    eligible = [c for c in cases if c.check]
    direct = {}
    for case in eligible:
        context = [Turn(role, text) for role, text in case.history] + [Turn("user", case.text)]
        _, direct[case.example_id] = plan_turn(planner, context)
    return {
        "archive_sha256": digest(path),
        "replies": len(cases),
        "same_word_pairs": n,
        "distinct_reply_pairs": changed,
        "factual_controls": len(eligible),
        "original_factual_pass": sum(check_reply(c, replies[c.example_id]) for c in eligible),
        "direct_factual_pass": sum(check_reply(c, direct[c.example_id]) for c in eligible),
        "direct_factual_n": sum(bool(reply) for reply in direct.values()),
        "new_hidden_generations": 0,
        "content_ratings": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "generate", "score", "archive"))
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=OUT / "outcomes")
    parser.add_argument("--archive", type=Path, default=CACHE)
    parser.add_argument("--url", type=local_server_url)
    parser.add_argument("--model-id")
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=56)
    parser.add_argument("--lora-id", type=int)
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    if args.mode == "archive":
        results = archived(args.archive)
        write_json(args.out / "archive.json", results)
        print(json.dumps(results, indent=2))
        return
    if args.ratings and args.mode != "score":
        parser.error("Use ratings only when scoring the original run")
    if args.mode == "generate" and not (args.url and args.model_id and args.max_tokens > 0):
        parser.error(
            "Use an existing loopback server and supply an immutable model ID and positive token limit"
        )
    if args.mode == "score":
        labels, jobs = scheduled(args.out)
        print(json.dumps(score(args.out, labels, jobs, args.ratings), indent=2))
        return
    if args.mode == "prepare":
        _, _, details = schedule(args.data, args.results, args.out)
        print(json.dumps(details, indent=2))
        return
    if args.mode == "generate":
        _, jobs = scheduled(args.out)
        adapters = None if args.lora_id is None else [{"id": args.lora_id, "scale": 1.0}]
        config = {"temperature": 0.0, "max_tokens": args.max_tokens, "slot": args.slot, "lora": adapters}
        run = args.out / "generation.json"
        if run.exists() and json.loads(run.read_text())["config"] != (config | {"model_id": args.model_id}):
            raise ValueError("Changed model or decoding settings. Use a new output directory")
        llm = Inkling(args.url, **config)
        llm.client.close()
        config["model_id"] = args.model_id
        with httpx.Client(timeout=120, trust_env=False) as llm.client:
            outputs = generate(llm, jobs, config, args.out)
        write_lines(args.out / "replies.jsonl", outputs)
        write_json(
            args.out / "generation.json",
            {
                "schedule": digest(args.out / "schedule.json"),
                "replies": digest(args.out / "replies.jsonl"),
                "config": config,
            },
        )
        print(json.dumps({"rows": len(outputs), "generation": str(run)}))


if __name__ == "__main__":
    main()

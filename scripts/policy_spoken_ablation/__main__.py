import argparse
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import httpx

from inkling_duplex.llm import Inkling
from inkling_duplex.policy import final_cue
from policy_spoken_arms import answer_hint, speech_hint
from policy_spoken_capture import BINDING, CHOICE, FREEZE, preflight
from policy_spoken_data import BASE, DATA, PANEL, REGIONS, SPLITS, acquire, file_hash, locked_panel, read, write_new
from policy_spoken_ledger import LEDGER, restore_inputs, restore_rows, verify
from policy_spoken_report import load_trials
from policy_spoken_run import URL, requests, spoken_reply, validate_launcher, validate_server, validated_rows
from policy_spoken_score import edit_distance, evaluate, paired, totals, words

DIR = BASE / "ablation"
LOCK = DIR / "registration.json"
TRIALS = DIR / "trials.jsonl"
LENGTHS = DIR / "lengths.json"
RESULT = DIR / "results.json"
ARMS = ("quoted", "suffix", "muted")
PAIRS = (
    ("quoted", "text"), ("guarded", "suffix"), ("suffix", "text"), ("guarded", "quoted"),
    ("compact", "muted"), ("muted", "text"), ("anchored", "guarded"),
)
METRICS = ("first_hit", "alias_exact", "exact_echo", "echo", "question", "nonresponse",
           "unpunctuated", "at_most_two_tokens", "token_cap", "unmatched_attempt")


def registration():
    paths = (FREEZE, BINDING, CHOICE, BASE / "dev.json", BASE / "dev_trials.jsonl", Path(__file__))
    return {
        "scope": "exploratory_development_only_after_dev_choice_before_viewing_held_replies",
        "bindings": {p.name: file_hash(p) for p in paths},
        "conditions": {
            "quoted": "escaped_quoted_ASR_without_suffix",
            "suffix": "raw_ASR_with_unchanged_delivery_suffix",
            "muted": "compact_without_urgency_or_hesitation_sentence_keep_out_of_scope_fallback",
        },
        "pairs": [list(pair) for pair in PAIRS],
        "metrics": list(METRICS),
        "exact_echo": "same_nonempty_normalized_word_sequence_as_ASR",
        "echo": "exact_echo_or_question_with_at_least_four_ASR_words_and_edit_fraction_at_most_one_quarter",
        "question": "ends_question_mark_after_stripping_outer_quotes",
        "truncation_check": "compare_server_prompt_tokens_to_separate_tokenize_and_56_token_budget",
        "timing_scope": "complete_utterances_only_no_endpoint_or_premature_speech_measurement",
        "order": "rotate_all_six_orders_reuse_sealed_cold_baselines_no_reselection",
        "subsets": ["out_of_scope", "eligible_no_hint", "urgency", "hesitation"],
    }


def derive(record):
    text, cue = record["heard"], record["cue"]
    quoted, end = json.JSONDecoder().raw_decode(cue)
    jobs = record["requests"]
    base = jobs["text"]
    plain = base["prompt"]
    if (
        not text or text != quoted or plain.count(text) != 1
        or plain.replace(text, cue) != jobs["guarded"]["prompt"]
        or any(job["source"] != "model" for job in jobs.values())
    ):
        raise ValueError("Unmatched prompt or non-model response")
    muted = jobs["compact"].copy()
    if answer_hint(text) and (instruction := speech_hint(text, cue)):
        if muted["prompt"].count(instruction) != 1:
            raise ValueError("Expected one compact delivery instruction")
        muted["prompt"] = muted["prompt"].replace(instruction, "")
    return record | {"requests": {
        "quoted": base | {"prompt": plain.replace(text, cue[:end])},
        "suffix": base | {"prompt": plain.replace(text, text + cue[end:])},
        "muted": muted,
    }}


def structure(heard, reply, tokens):
    user, answer = words(heard), words(reply)
    text = reply.strip().strip('"“”‘’').strip()
    exact = bool(answer) and user == answer
    question = text.endswith("?")
    return {
        "exact_echo": exact,
        "echo": exact or (question and len(user) >= 4 and 4 * edit_distance(user, answer) <= len(user)),
        "question": question,
        "unpunctuated": bool(text) and not text.endswith((".", "?", "!", "…")),
        "at_most_two_tokens": 0 < tokens <= 2,
    }


def replay(spec, panel):
    ledger = read(LEDGER)
    verify(ledger, spec)
    settings = SimpleNamespace(**spec["runtime"]["settings"], planner=None, check=None, join_unspoken=False)
    rows = {}
    for split in SPLITS:
        trials = load_trials(BASE / f"{split}_trials.jsonl")
        headers = {k: v for k, v in ledger["headers"].items() if k in trials}
        inputs = restore_inputs(headers, trials, settings)
        arms = spec["design"]["development"]
        if split == "dev":
            extra = {k: derive(v) for k, v in inputs.items()}
            jobs = list(requests(panel[split], extra, ARMS))
        else:
            arms = [*arms[:2], read(CHOICE)["winner"]]
        schedule = list(requests(panel[split], inputs, arms))
        outputs = list(restore_rows(schedule, trials, ledger[split]))
        rows[split] = (inputs, schedule, outputs, arms)
    return rows, jobs


def run(decoder, jobs, baseline, until, resume):
    def check_time():
        if (until - datetime.now(UTC)).total_seconds() < 16:
            raise SystemExit("Stop before the end of the allocated decoder slot")

    check_time()
    if not (BASE / "test.json").is_file() or LENGTHS.exists() or TRIALS.exists() != resume:
        raise ValueError("Expected sealed primary score and matching resume state")
    prior = validated_rows(TRIALS, jobs, partial=True) if resume else []
    validate_launcher(decoder)
    llm = Inkling(URL, append_prefill=True, **{k: decoder[k] for k in ("max_tokens", "temperature", "slot", "lora")})
    llm.client.close()
    with httpx.Client(timeout=45, trust_env=False) as client:
        llm.client = client
        validate_server(client, decoder)
        started = time.perf_counter()
        with TRIALS.open("a" if resume else "x") as out:
            for i, (meta, job) in enumerate(jobs[len(prior):], len(prior) + 1):
                check_time()
                before = time.perf_counter()
                result = spoken_reply(llm, job, decoder["max_tokens"])
                result["seconds"] = round(time.perf_counter() - before, 4)
                out.write(json.dumps(meta | result, allow_nan=False) + "\n")
                out.flush()
                if i % 12 == 0:
                    print("dev ablation", i, len(jobs), round(time.perf_counter() - started, 1), flush=True)
        validated_rows(TRIALS, jobs)
        lengths = {}
        schedules = [baseline[s][1] for s in SPLITS] + [jobs]
        for batch in schedules:
            for meta, job in batch:
                check_time()
                if meta["request"] not in lengths:
                    lengths[meta["request"]] = len(llm.tokenize(job["prompt"])) if job["prompt"] else 0
        write_new(LENGTHS, lengths)
    print("released decoder", len(lengths), "unique requests", file_hash(TRIALS))


def timing(rows, lengths, decoder):
    live = [r for r in rows if r["source"] == "model"]
    prompts = [r["prompt_tokens"] for r in live]
    errors = [r["prompt_tokens"] - lengths[r["request"]] for r in live]
    return {
        "model_calls": len(live),
        "cache_tokens": sum(r["cached"] for r in rows),
        "seconds": round(sum(r["seconds"] for r in rows), 4),
        "median_seconds": median(r["seconds"] for r in rows),
        "prompt_tokens_min_median_max": [min(prompts), median(prompts), max(prompts)],
        "prompt_minus_tokenize": {str(k): v for k, v in sorted(Counter(errors).items())},
        "over_context_with_budget": sum(p + decoder["max_tokens"] > decoder["n_ctx"] for p in prompts),
        "predicted_tokens": sum(r["tokens"] for r in rows),
    }


def compare(rows, observations, inputs, left, right, uncertainty):
    by_arm = {(o["key"], o["arm"]): o for o in observations}
    changes = Counter()
    for key in inputs:
        a, b = by_arm[key, left], by_arm[key, right]
        group = "changed_prompt" if a["request"] != b["request"] else "identical_prompt"
        changes[group] += 1
        changes[group + "_different_reply"] += int(a["reply"] != b["reply"])
    return {
        "replays": dict(changes),
        **{k: paired(rows, left, right, k, uncertainty) for k in ("first_hit", "echo")},
    }


def scope(record):
    text, cue = record["heard"], record["cue"]
    if not answer_hint(text):
        return "out_of_scope"
    if not speech_hint(text, cue):
        return "eligible_no_hint"
    return "urgency" if final_cue(text, cue).get("urgency") == "high" else "hesitation"


def report(spec, metadata, panel, baseline, jobs):
    lengths = read(LENGTHS)
    output = {
        "registration": file_hash(LOCK), "outputs": file_hash(TRIALS), "lengths": file_hash(LENGTHS),
        "primary_ledger": file_hash(LEDGER), "primary_score": file_hash(BASE / "test.json"),
    }
    for split, (inputs, _, base, original) in baseline.items():
        extra = validated_rows(TRIALS, jobs) if split == "dev" else []
        observations = base + extra
        arms = [*original, *ARMS] if extra else original
        rows, _ = evaluate(panel[split], metadata, spec["selection"]["aliases"], inputs, observations, arms)
        for r, item in zip(rows, observations, strict=True):
            r.update(structure(inputs[r["key"]]["heard"], item["reply"], item["tokens"]))
        output[split] = {
            a: totals([r for r in rows if r["arm"] == a], METRICS)
            | timing([r for r in observations if r["arm"] == a], lengths, spec["runtime"]["decoder"])
            for a in arms
        }
        if split == "dev":
            output["paired_dev"] = {
                f"{a}-{b}": compare(rows, observations, inputs, a, b, spec["design"]["uncertainty"])
                for a, b in PAIRS
            }
            groups = {k: scope(t) for k, t in inputs.items()}
            output["dev_subsets"] = {
                group: {
                    arm: totals([r for r in rows if r["arm"] == arm and groups[r["key"]] == group], METRICS)
                    for arm in arms
                }
                for group in registration()["subsets"]
            }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "run", "archive", "verify"))
    parser.add_argument("--until", type=datetime.fromisoformat)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec = preflight(scoring=args.stage in ("archive", "verify"))
    if args.stage == "freeze":
        if (BASE / "test.json").exists() or (BASE / "test_codes.json").exists():
            raise ValueError("Register before unblinding withheld results")
        write_new(LOCK, registration())
        print("registered", file_hash(LOCK))
        return
    if read(LOCK) != registration():
        raise ValueError("Changed diagnostic setup")
    acquire(DATA, spec["files"])
    questions, metadata = locked_panel(spec)
    panel = {s: [r for r in questions if r["split"] == s] for s in SPLITS}
    baseline, jobs = replay(spec, panel)
    if len(jobs) != len(panel["dev"]) * len(REGIONS) * len(ARMS):
        raise ValueError("Incorrect diagnostic count")
    if args.stage == "run":
        if args.until is None or args.until.tzinfo is None:
            parser.error("Provide the decoder slot cutoff with a time zone")
        run(spec["runtime"]["decoder"], jobs, baseline, args.until, args.resume)
        return
    results = report(spec, metadata, panel, baseline, jobs)
    if args.stage == "archive":
        write_new(RESULT, results)
    elif read(RESULT) != results:
        raise ValueError("Changed diagnostic results")
    print("diagnostic", len(jobs), "development calls", file_hash(RESULT))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import httpx
import numpy as np

from inkling_duplex.llm import (
    RANKING_GUIDANCE,
    VOICE_PERSONA,
    Inkling,
    TinkerInkling,
    Turn,
    render_prompt,
)
from inkling_duplex.policy import POLICY_GUIDANCE, plan_reply
from inkling_duplex.policy_planner import ReplyPlanner

PLANNER_MODES = {
    "planner": "fused",
    "planner_text": "text",
    "planner_none": "none",
    "planner_swapped": "fused",
}
PLANNER_SUITES = (
    "ami",
    "ami_all",
    "icsi",
    "icsi_audio",
    "planner_controls",
    "planner_compounds",
    "planner_focus",
)

ARMS = (
    "raw",
    "guarded",
    "policy",
    "swapped",
    "missing",
    "raw_missing",
    "text",
    "raw_swapped",
    "masked",
    "raw_masked",
    "calibrated",
    "calibrated_swapped",
    *PLANNER_MODES,
)
SWAPS = ("swapped", "raw_swapped", "calibrated_swapped", "planner_swapped")
CALIBRATED = ("calibrated", "calibrated_swapped")
SPEECH_ARMS = ("policy", "swapped", *CALIBRATED, "missing")
CACHE = Path("out/phase4c_converged/tinker_mini/paired/eval_final.jsonl")
LIVE = Path("out/live_v5/verified/e2e_report.json")


@cache
def frozen_planner():
    path = Path(__file__).resolve().parents[1] / "experiments/policy/planner.json"
    return ReplyPlanner.from_file(path)


@dataclass(frozen=True)
class Request:
    action: str
    prompt: str = ""
    direct_reply: str = ""


def without_affect(cue):
    if not cue:
        return cue
    _, end = json.JSONDecoder().raw_decode(cue)
    return cue[:end] + re.sub(r"\s+(?:tone|arousal|valence)=\S+", "", cue[end:])


def request(history, text, cue, arm, *, span=None):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ("missing", "raw_missing"):
        cue = json.dumps(" ".join(text.split()), ensure_ascii=False) + " evidence=missing"
    if arm in ("masked", "raw_masked"):
        cue = without_affect(cue)
    turns = [Turn(role, message) for role, message in history]
    system, action = VOICE_PERSONA, arm
    if arm in CALIBRATED and span is None:
        raise ValueError("Calibrated generation requires the original acoustic scores")
    if arm in ("policy", "swapped", "missing", "guarded", "masked", *CALIBRATED, *PLANNER_MODES):
        turns = [Turn(t.role, t.text.replace("<|", "< |")) for t in turns]
        messages = [t.text for t in turns]
        if arm in PLANNER_MODES:
            plan = frozen_planner().plan(text, cue, history=messages, span=span, mode=PLANNER_MODES[arm])
        else:
            plan = plan_reply(text, cue, history=messages, span=span if arm in CALIBRATED else None)
        if plan.direct_reply:
            return Request(plan.action, direct_reply=plan.direct_reply)
        if arm != "guarded":
            system += POLICY_GUIDANCE
            text, action = plan.rendered_text, plan.action
    if arm in ("raw", "guarded", "raw_missing", "raw_swapped", "raw_masked"):
        system += RANKING_GUIDANCE
        turns.append(Turn("user", text, cue_suffix=cue))
    else:
        turns.append(Turn("user", text))
    return Request(action, prompt=render_prompt(system, turns, effort=0, think=False))


def prepare(cases, arms):
    from policy_cases import group_cases, swap_cues

    group_cases(cases)
    jobs = []
    for arm in arms:
        for c in swap_cues(cases) if arm in SWAPS else cases:
            job = request(c.history, c.text, c.cue, arm, span=c.span)
            jobs.append({"id": c.example_id, "arm": arm, **asdict(job)})
    return jobs


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_lines(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plan_audit(cases, count_tokens):
    from policy_metrics import hint_scores

    plans = prepare(cases, ("raw", "policy", "missing"))
    matched, missing = [
        {job["id"]: job["action"] for job in plans if job["arm"] == arm} for arm in ("policy", "missing")
    ]
    results = {
        "response_hints": hint_scores(cases, matched),
        "missing_hints": hint_scores(cases, missing),
        "direct_replies": dict(
            Counter(j["action"] for j in plans if j["arm"] == "policy" and j["direct_reply"])
        ),
    }
    choices = [c for c in cases if c.condition in ("firm", "hesitant")]
    masked = prepare(choices, ["masked"])
    results["choice_mask_check"] = {
        "n": len(choices),
        "tone_tag_present": dict(Counter(c.condition for c in choices if " tone=" in c.cue)),
        "action_changed": sum(job["action"] != matched[job["id"]] for job in masked),
    }
    if count_tokens:
        tokenizer = TinkerInkling()
        token_counts = {
            arm: {j["id"]: len(tokenizer.tokenize(j["prompt"])) for j in plans if j["arm"] == arm}
            for arm in ("raw", "policy")
        }
        common = [k for k, n in token_counts["policy"].items() if n]
        results["prompt_tokens_generated_cases"] = {
            "n": len(common),
            **{
                arm: round(float(np.mean([totals[k] for k in common])), 3)
                for arm, totals in token_counts.items()
            },
        }
    return results


def replay(path):
    from policy_cases import cached_cases
    from policy_metrics import compare_recorded, paired_effect, response_scores

    recorded = {}
    cases, baseline = cached_cases(path, recorded)
    jobs = prepare(cases, ("guarded",))
    guarded = {j["id"]: j["direct_reply"] or baseline[j["id"]] for j in jobs}
    changes = [j for j in jobs if j["direct_reply"]]
    result = {
        "sha256": digest(path.read_bytes()),
        "direct_replies": dict(Counter(j["action"] for j in changes)),
        "unchanged": len(cases) - len(changes),
    }
    phase3 = any(c.condition == "trailing" for c in cases)
    result["original_action_regex"] = compare_recorded(cases, baseline, recorded, phase3=phase3)
    for name, outputs in (("cached", baseline), ("guarded", guarded)):
        result[name] = response_scores(cases, outputs, phase3=phase3)
    result["guarded_minus_cached"] = paired_effect(cases, baseline, guarded, phase3=phase3)
    return result, [
        {"id": j["id"], "action": j["action"], "old": baseline[j["id"]], "new": j["direct_reply"]}
        for j in changes
    ]


def offline(args):
    from policy_cases import controls, live_cases, phase5_cases, speech_cases
    from policy_metrics import response_scores, speech_hint_scores

    design = {}
    cases, shared = phase5_cases(args.data, design)
    speech = speech_cases(args.data)
    speech_jobs = prepare(speech, SPEECH_ARMS)
    report = {
        "phase5_design": design,
        "phase5": plan_audit(cases, args.count_tokens),
        "phase5_novel_text": plan_audit([c for c in cases if c.text not in shared], False),
        "speech": {
            "clips": len(speech),
            "speakers": len({c.speaker for c in speech}),
            "wordings": len({c.text for c in speech}),
            "unique_decodes": len({j["prompt"] for j in speech_jobs if j["prompt"]}),
            "hints": speech_hint_scores(speech, speech_jobs),
        },
        "replays": {},
    }
    for path in args.cache:
        data, changes = replay(path)
        report["replays"][str(path)] = data
        write_lines(args.out / f"changes_{data['sha256'][:10]}.jsonl", changes)
    checks = controls()
    jobs = prepare(checks, ["policy"])
    direct = {j["id"]: j["direct_reply"] for j in jobs if j["direct_reply"]}
    report["controls"] = {
        "n": len(checks),
        "direct": response_scores([c for c in checks if c.example_id in direct], direct),
        "requires_generation": len(checks) - len(direct),
        "known_value_bypasses": sum(c.check == "value" and c.example_id in direct for c in checks),
    }
    if args.live.is_file():
        samples = live_cases(args.live)
        plans = prepare(samples, ["policy"])
        report["live_plan_actions"] = {j["id"]: j["action"] for j in plans}
        write_lines(args.out / "live_plans.jsonl", plans)
    write_json(args.out / "offline.json", report)
    print("phase5", report["phase5"])
    for name, result in report["replays"].items():
        print(
            name,
            result["direct_replies"],
            {key: result[key]["legacy_action_regex"]["all"] for key in ("cached", "guarded")},
        )
    print("controls", report["controls"])


def completion_key(prompt, config):
    return digest(json.dumps([config, prompt], sort_keys=True).encode())


def cache_completion(llm, prompt, config, directory):
    key = completion_key(prompt, config)
    path = directory / f"{key}.json"
    if path.exists():
        entry = json.loads(path.read_text())
        if entry["key"] != key:
            raise ValueError(f"Wrong generation cache key in {path}")
        return entry
    started = time.perf_counter()
    reply = llm.complete(prompt)
    row = {
        "key": key,
        "reply": reply,
        "decode_seconds": time.perf_counter() - started,
    }
    write_json(path, row)
    return row


def generate(llm, jobs, config, out):
    ordered = sorted(jobs, key=lambda j: j["prompt"])
    decoded = {}
    rows = []
    unique = len({j["prompt"] for j in jobs if j["prompt"]})
    for job in ordered:
        prompt = job["prompt"]
        if prompt:
            if prompt not in decoded:
                decoded[prompt] = cache_completion(llm, prompt, config, out / "decodes")
                print(f"Decoded or reused {len(decoded)}/{unique}", flush=True)
            result = decoded[prompt]
        else:
            result = {"reply": job["direct_reply"], "key": None}
        rows.append(
            {
                "id": job["id"],
                "arm": job["arm"],
                "action": job["action"],
                "direct": bool(job["direct_reply"]),
                **result,
            }
        )
    return rows


def score_arms(cases, rows):
    from policy_cases import swap_cues
    from policy_metrics import paired_effect, response_scores

    summary = {}
    outputs = {}
    for arm in sorted({r["arm"] for r in rows}):
        by_id = {r["id"]: r["reply"] for r in rows if r["arm"] == arm}
        subset = list(swap_cues(cases)) if arm in SWAPS else cases
        if set(by_id) != {c.example_id for c in subset} or len(by_id) != sum(r["arm"] == arm for r in rows):
            raise ValueError(f"Incomplete or duplicate {arm} generation")
        outputs[arm] = by_id
        summary[arm] = response_scores(subset, by_id)
        summary[arm]["direct"] = sum(r["direct"] for r in rows if r["arm"] == arm)
    if "raw" in outputs:
        for arm in ("guarded", "policy", "planner", "planner_text", "planner_none"):
            if arm in outputs:
                summary[arm]["minus_raw"] = paired_effect(cases, outputs["raw"], outputs[arm])
    if "planner" in outputs:
        aligned = outputs["planner"]
        for arm in ("planner_swapped", "planner_text", "planner_none"):
            if arm in outputs:
                summary[arm]["paired_with_planner"] = {
                    "n": len(outputs[arm]),
                    "reply_changed": sum(reply != aligned[k] for k, reply in outputs[arm].items()),
                }
    if "text" in outputs and any(c.check for c in cases):
        for arm in ("planner", "planner_text", "planner_none"):
            if arm in outputs:
                summary[arm]["minus_text"] = paired_effect(cases, outputs["text"], outputs[arm])
    return summary


def local_server_url(value):
    if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost|\[::1\]):[1-9]\d{0,4}", value):
        raise argparse.ArgumentTypeError("Use the existing local Inkling server on a loopback port")
    if int(value.rsplit(":", 1)[1]) > 65535:
        raise argparse.ArgumentTypeError("Out-of-range local port")
    return value


def planner_examples(suite, directory):
    from policy_ami import block_templates, evaluation_rows, read_rows
    from policy_cases import planner_cases
    from policy_icsi import read_icsi

    cases = []
    if suite in ("ami", "ami_all", "planner_focus"):
        complete, novel = evaluation_rows(directory)
        cases.extend(planner_cases(complete if suite == "ami_all" else novel))
    if suite in ("icsi", "icsi_audio", "planner_focus"):
        manifest = json.loads((directory / "icsi_inputs.json").read_text())
        if suite == "icsi_audio":
            rows = [r for r in read_icsi(directory, manifest, "audio") if not r["overlap"]]
        else:
            full = read_icsi(directory, manifest, "text")
            rows = [r | {"cue": ""} for r in block_templates(read_rows(directory, "train"), full)]
        cases.extend(planner_cases(rows, "icsi"))
    if suite == "planner_focus":
        model = frozen_planner()
        cases = [
            c
            for c in cases
            if any(model.plan(c.text, cue).action == "tentative" for cue in (c.cue, c.swapped_cue, ""))
        ]
    return cases


def suite_cases(args):
    from policy_cases import (
        cached_cases,
        canary,
        controls,
        live_cases,
        phase5_cases,
        planner_compounds,
        planner_controls,
        speech_cases,
    )

    if args.suite == "planner_controls":
        return planner_controls()
    if args.suite == "planner_compounds":
        return planner_compounds()
    if args.suite in PLANNER_SUITES:
        return planner_examples(args.suite, args.planner_data)
    if args.suite == "speech":
        return speech_cases(args.data)
    if args.suite == "live":
        return live_cases(args.live)
    if args.suite == "controls":
        return controls()
    if args.suite == "phase4":
        return cached_cases(args.cache[0])[0]
    cases, shared = phase5_cases(args.data)
    if args.suite == "canary":
        return canary(cases, shared)
    if args.suite == "novel":
        return [c for c in cases if c.text not in shared]
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("offline", "prompts", "generate"))
    parser.add_argument("--data", type=Path, default=Path("out/causal_prosody_v4"))
    parser.add_argument("--planner-data", type=Path, default=Path("out/policy/planner"))
    parser.add_argument("--cache", type=Path, nargs="+", default=[CACHE])
    parser.add_argument("--live", type=Path, default=LIVE)
    parser.add_argument("--out", type=Path, default=Path("out/policy"))
    parser.add_argument("--count-tokens", action="store_true")
    parser.add_argument(
        "--suite",
        choices=(
            "canary",
            "phase4",
            "phase5",
            "novel",
            "controls",
            "live",
            "speech",
            *PLANNER_SUITES,
        ),
        default="canary",
    )
    parser.add_argument("--arms", choices=ARMS, nargs="+")
    parser.add_argument("--url", type=local_server_url)
    parser.add_argument(
        "--model-id", help="Immutable model, adapter and server build identifier for generation caching"
    )
    parser.add_argument("--max-tokens", type=int, default=72)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--lora-id", type=int)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    args = parser.parse_args()
    if args.mode == "offline":
        offline(args)
        return
    if args.arms is None:
        if args.suite == "icsi":
            args.arms = ("text", "planner_none", "planner_text")
        elif args.suite in PLANNER_SUITES:
            args.arms = ("text", "policy", *PLANNER_MODES)
        else:
            args.arms = SPEECH_ARMS if args.suite == "speech" else ARMS[:5]
    if len(args.arms) != len(set(args.arms)):
        parser.error("Duplicate arm")
    if args.mode == "generate" and not (args.url and args.model_id and args.max_tokens > 0):
        parser.error("generate requires --url, --model-id and a positive token limit")
    cases = suite_cases(args)
    if args.suite != "speech" and set(args.arms).intersection(CALIBRATED):
        parser.error("Calibrated arms require --suite speech")
    jobs = prepare(cases, args.arms)
    out = args.out / args.suite
    write_lines(out / "requests.jsonl", jobs)
    print(
        f"{len(cases)} cases, {len(jobs)} jobs, {len({j['prompt'] for j in jobs if j['prompt']})} unique decodes"
    )
    if args.mode == "prompts":
        return
    adapters = None if args.lora_id is None else [{"id": args.lora_id, "scale": args.lora_scale}]
    config = {
        "model_id": args.model_id,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "lora": adapters,
        "slot": args.slot,
    }
    llm = Inkling(args.url, temperature=0.0, max_tokens=args.max_tokens, slot=args.slot, lora=adapters)
    llm.client.close()
    with httpx.Client(timeout=120, trust_env=False) as client:
        llm.client = client
        rows = generate(llm, jobs, config, out)
    write_lines(out / "replies.jsonl", rows)
    report = {"config": config, "arms": score_arms(cases, rows)}
    write_json(out / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

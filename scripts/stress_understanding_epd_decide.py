import argparse
import json

from scripts.stress_understanding_epd import EPD, FILES, write_or_verify
from scripts.stress_understanding_epd_predict import (
    ARMS,
    EXPERIMENTS,
    PRIVATE,
    SOURCE,
    parse_rows,
)
from scripts.stress_understanding_epd_score import credits, delta
from scripts.stress_understanding_source import checked, sha

RULES = EXPERIMENTS / "stress_epd_decisions.json"


def strict_difference(values, pairs, clusters):
    net = {}
    for k, twin in pairs.items():
        if k < twin:
            net[k] = int(values[k] == values[twin] == 1) - int(values[k] == values[twin] == 0)
    return delta(net, dict.fromkeys(net, 0), clusters, exact=True)


def gate(arm, strict):
    same = arm["same_input_advantage"]
    advantage = arm["advantages"]
    checks = {
        "above_text_only": advantage["neutral"]["ci95"][0] > 0,
        "above_shuffle": advantage["randomized"]["ci95"][0] > 0,
        "above_swap": advantage["other"]["ci95"][0] > 0,
        "above_position": advantage["position"]["ci95"][0] > 0,
        "same_input_effect": same is not None and same["ci95"][0] > 0,
        "positive_all_speakers": len(arm["actors"]) == 6
        and all(a["accuracy"] > 0.5 for a in arm["actors"].values()),
        "both_right_exceed_both_wrong": strict["ci95"][0] > 0,
    }
    return {"checks": checks, "go": all(checks.values()), "strict_difference": strict}


def decide(report, strict, same_asr, negative):
    arms = {k: gate(report[k], strict[k]) for k in ARMS}
    matched = report["incremental_minus_raw"]["ci95"][0] > 0
    reply_study = all(a["go"] for a in arms.values()) and same_asr
    hazards = negative["fact_intervention"]
    failures = ["no_listener_reply_labels", "no_open_reply_generation", "no_end_to_end_turn_latency"]
    if hazards["wrong"] or hazards["conflicting"]:
        failures.append("factual_control_violations")
    if negative["stress_asr"]["gain"]["ci95"][1] < 0:
        failures.append("negative_transfer_to_interpretation")
    return {
        "arm_evidence": arms,
        "reference_primary": report["reference"]["advantages"]["neutral"]["ci95"][0] > 0,
        "identical_asr_surfaces": same_asr,
        "incremental_timing_improvement": same_asr and matched,
        "independent_reply_trial": "GO" if reply_study else "STOP",
        "use_for_live_replies": "STOP",
        "live_blockers": failures,
    }


def evaluate(lock_hash):
    rules = json.loads(RULES.read_bytes())
    lock = json.loads(checked(EXPERIMENTS / "stress_epd_lock.json", lock_hash))
    if lock["protocol"] != rules["protocol"]:
        raise ValueError("Unrecognized primary protocol")
    negative = json.loads(checked(EXPERIMENTS / "stress_epd_negative.json", rules["negative"]))
    raw = (EPD / "readout.json").read_bytes()
    report = json.loads(raw)
    if report["prediction_lock"] != lock_hash:
        raise ValueError("Mismatched readout")
    pairs = {
        k: r["other"] for k, r in parse_rows(checked(PRIVATE / "pairs.jsonl", lock["blind"]["pairs"])).items()
    }
    answers = parse_rows(checked(EPD / FILES[3], SOURCE["fingerprints"][FILES[3]]))
    strict = {}
    transcripts = {}
    for arm in ARMS:
        rows = parse_rows(checked(PRIVATE / (arm + ".jsonl"), lock["arms"][arm]))
        scores = credits(rows, answers)["contrast"]
        strict[arm] = strict_difference(scores, pairs, {k: r["reference"] for k, r in rows.items()})
        transcripts[arm] = {k: r["transcript"] for k, r in rows.items()}
    result = decide(report, strict, transcripts["raw"] == transcripts["incremental"], negative)
    result.update(rules=sha(RULES.read_bytes()), readout=sha(raw))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prediction-lock", required=True)
    result = evaluate(p.parse_args().prediction_lock)
    content = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    write_or_verify(EPD / "decisions.json", content, True)
    print(content.decode())

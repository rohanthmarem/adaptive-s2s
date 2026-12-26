import argparse
import json
import math
from pathlib import Path

from scripts.mapaction_report import MAIN, OUT
from scripts.maptask_download import ROOT, checksum, read_checked
from scripts.maptask_eval import load_records
from scripts.maptask_open_report import counts, paired, pairs
from scripts.maptask_report import common_surfaces
from scripts.v6_qwen_report import DEST, FOLDER, SEAL, outputs

PLAN = FOLDER / "scope_protocol.json"


def scope(posterior, margin):
    if not math.isfinite(margin) or not 0 <= posterior <= 1:
        raise ValueError("Invalid posterior or conditional odds")
    if posterior == 0 or math.log(posterior) - margin > 0:
        raise ValueError("Indeterminate inclusion probability")
    probability = posterior + math.exp(math.log(posterior) - margin)
    if probability > 1 + 1e-10:
        raise ValueError("Invalid probability mass")
    return min(1., probability)


def allow(action, gate, probability, mode, cut=.5):
    if mode == "agree":
        return action if action == gate else -1
    if mode == "scope":
        return action if probability > cut else -1
    raise ValueError("Unknown gate")


def inventory(rows, spec):
    qwen = json.loads(read_checked(SEAL, spec["qwen"]))
    directory = DEST / "studies" / qwen["receipt"]["job"]
    epoch = qwen["selected"]
    for name in ("dev0.npz", f"dev{epoch}.npz"):
        if checksum(directory / name) != qwen["receipt"]["outputs"][name]:
            raise ValueError("Qwen development scores changed")
    return outputs(directory, "dev", rows, epoch)


def gate_scores(arm, names, pins):
    path = OUT / "predictions" / (arm + ".json")
    payload = json.loads(read_checked(path, pins["scores"][arm]))
    if payload["ids"] != names or payload["arm"] != arm:
        raise ValueError("Mismatched conversation rows")
    scores = payload["scores"]["dev"]
    probability = [scope(p, m) for p, m in zip(scores["posterior"], scores["choice"], strict=True)]
    return tuple(dict(zip(names, field, strict=True))
                 for field in (probability, scores["actions"][MAIN], scores["choice"]))


def measure(rows, by_id, matched, choice, accepted, baseline):
    tally = counts(rows, accepted)
    tally["instruction_errors"] = sum(r["act"] == "instruct" and accepted[r["id"]] == 1 for r in rows)
    tally["request_hits"] = sum(r["target"] == 1 and accepted[r["id"]] == 1 for r in rows)
    probes = {}
    for name, examples in matched.items():
        result = paired(by_id, examples, choice, accepted, baseline if name == "primary" else None)
        result.pop("rank")
        probes[name] = result
    return {"all": tally, "pairs": probes}


def run(path):
    spec = json.loads(PLAN.read_bytes())
    if spec["split"] != "dev":
        raise ValueError("This diagnostic permits only development predictions")
    rows = load_records("dev")
    by_id = {r["id"]: r for r in rows}
    names = list(by_id)
    pins = json.loads(read_checked(ROOT / "experiments/reasoning/mapaction_lock.json", spec["gates"]))
    qwen = inventory(rows, spec)
    matched = pairs(rows, common_surfaces("target"))
    gates = {key: gate_scores(key, names, pins) for key in spec["gate_models"]}
    baseline = gates["full"][1]
    results = {}
    for key, (probability, actions, choice) in gates.items():
        results[key] = measure(rows, by_id, matched, choice, actions, baseline)
        for model, (logits, decisions) in qwen.items():
            if key == "full":
                results[model] = measure(rows, by_id, matched, logits, decisions, baseline)
            for mode in spec["policies"]:
                kept = {k: allow(decisions[k], actions[k], probability[k], mode, spec["scope_cut"]) for k in names}
                if any(a != -1 and a != decisions[k] for k, a in kept.items()):
                    raise ValueError("A veto changed the decoded answer")
                results[f"{key}/{mode}/{model}"] = measure(rows, by_id, matched, logits, kept, baseline)
    report = {"code": checksum(Path(__file__)), "spec": checksum(PLAN),
              "split": "dev", "arms": results}
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, record in results.items():
        if name not in ("full", "audio", "text_context") and not name.endswith("/audio"):
            continue
        info = record["all"]
        print(name, record["pairs"]["primary"]["both_right"], info["instruction_errors"],
              *(round(info[f], 4) for f in ("request_precision", "request_recall", "other_to_ack")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)

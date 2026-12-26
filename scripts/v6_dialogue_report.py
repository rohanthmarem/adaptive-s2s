import argparse
import json
from pathlib import Path

import numpy as np

from scripts.maptask_download import ROOT, WORK, checksum
from scripts.maptask_eval import load_records
from scripts.maptask_open_report import counts, paired, pairs
from scripts.maptask_report import common_surfaces, rounded
from scripts.run_v6_colab import verify_download
from scripts.run_v6_dialogue import sources
from scripts.v6_dialogue_pack import DEST, OPTIONS, PROTOCOL
from scripts.v6_qwen_scope import PLAN as SCOPE
from scripts.v6_qwen_scope import gate_scores


def decisions(names, data):
    choices = OPTIONS["choices"]
    if data.shape != (len(names), 4) or len(set(names)) != len(names) or not np.isfinite(data).all():
        raise ValueError("Expected one finite prediction per turn")
    token = data[:, 3]
    literal = np.isin(token, choices)
    best = np.take(choices, np.argmax(data[:, :3], axis=1))
    if (np.any((token < 0) | (token >= 248320) | (np.floor(token) != token))
            or np.any(literal & (token != best))):
        raise ValueError("Invalid greedy token or contradictory letter logits")
    scores = dict(zip(names, (data[:, 0] - data[:, 1]).tolist(), strict=True))
    action = {choices[0]: 1, choices[1]: 0}
    actions = {name: action.get(t, -1) for name, t in zip(names, token, strict=True)}
    return scores, actions, int((token == choices[2]).sum()), int((~literal).sum())


def summarize(rows, matched, data):
    scores, actions, other, off = decisions([r["id"] for r in rows], data)
    by_id = {r["id"]: r for r in rows}
    code = dict(zip((1, 0, None), OPTIONS["choices"], strict=True))
    expected = [code[r["target"]] for r in rows]
    strict = {tag: paired(by_id, subset, scores, actions) for tag, subset in matched.items()}
    return {"all": counts(rows, actions), "strict": strict, "other": other, "off": off,
            "literal_correct": int((data[:, 3] == expected).sum()),
            "instruction_errors": sum(actions[r["id"]] == 1 and r["act"] == "instruct" for r in rows)}


def validate(folder):
    verify_download(folder, folder.name)
    trainer = ROOT / "scripts/v6_dialogue_gpu.py"
    source = json.loads((folder / "source.json").read_bytes())
    expected = {k: checksum(p) for k, p in {**sources(), trainer.name: trainer}.items()}
    info = json.loads((folder / "complete.json").read_bytes())
    config = OPTIONS["training"]
    outputs = {"text.pt", "dev.npz"}
    for name in ("frozen", "joint_1", "joint_2"):
        outputs.update((name + ".pt", name + "_head.pt"))
    if (source != expected or info["protocol"] != checksum(PROTOCOL)
            or info["inputs"] != checksum(DEST / "inputs.json")
            or len(info["loss"]) != config["epochs"] or not np.isfinite(info["loss"]).all()
            or len(info["export_errors"]) != config["epochs"] + 1
            or not all(0 <= value <= .001 for value in info["export_errors"])
            or set(info["outputs"]) != outputs):
        raise ValueError("Unrecognized audio study")
    manifest = json.loads((DEST / "inputs.json").read_bytes())
    if checksum(WORK / "dev/integrity.json") != manifest["inputs"]["dev"]["index"]:
        raise ValueError("Development split changed")
    required = {"text", "text_raw", "joint_1/audio"}
    for prefix in ("frozen", "joint_2"):
        required.update(prefix + "/" + key for key in ("audio", "zero", "permuted", "no_prior"))
    with np.load(folder / "dev.npz", allow_pickle=False) as raw:
        if set(raw.files) != required:
            raise ValueError("Incomplete comparisons")
        return info, {k: raw[k] for k in raw.files}


def run(folder, output):
    from scripts.maptask_download import read_checked
    from scripts.v6_qwen_prepare import DEST as PRIOR
    from scripts.v6_qwen_report import decode
    from scripts.v6_qwen_scope import SEAL

    info, results = validate(folder)
    rows = load_records("dev")
    by_id = {r["id"]: r for r in rows}
    matched = pairs(rows, common_surfaces("target"))
    if len(rows) != 5401 or len(matched["primary"]) != 98:
        raise ValueError("Development population changed")
    table = {name: summarize(rows, matched, data) for name, data in results.items()}
    actions = {name: decisions(list(by_id), data)[1] for name, data in results.items()}
    spec = json.loads(SCOPE.read_bytes())
    if spec["qwen"] != OPTIONS["prior"]:
        raise ValueError("The prior model changed")
    receipt = json.loads(read_checked(SEAL, OPTIONS["prior"]))["receipt"]
    binary = PRIOR / "studies" / receipt["job"] / "dev3.npz"
    if checksum(binary) != receipt["outputs"]["dev3.npz"]:
        raise ValueError("The binary readout changed")
    with np.load(binary) as archive:
        closed_scores, closed = decode(rows, archive["audio"])
    lock = ROOT / "experiments/reasoning/mapaction_lock.json"
    p, _, _ = gate_scores("full", list(by_id), json.loads(read_checked(lock, spec["gates"])))
    actions["full/scope/audio"] = {k: closed[k] if p[k] > spec["scope_cut"] else -1 for k in by_id}
    reference = actions["full/scope/audio"]
    baseline = {"all": counts(rows, reference),
                "strict": {key: paired(by_id, value, closed_scores, reference) for key, value in matched.items()}}
    main = OPTIONS["primary"]
    scores = decisions(list(by_id), results[main])[0]
    deltas = {}
    for name in OPTIONS["comparators"]:
        comparison = paired(by_id, matched["primary"], scores, actions[main], actions[name])
        deltas[name] = {k: comparison[k + "_delta"] for k in ("group", "speaker")}
    actual, expected = table[main]["all"], OPTIONS["criteria"]
    checks = {
        field: (actual[field] or 0) >= expected[field]
        for field in ("request_precision", "request_recall")
    }
    for key, field in (("other_to_request", "unrelated_rate"), ("instruction_to_request", "instruction_rate"),
                       ("other_to_ack", "ack_on_other_rate")):
        checks[key] = actual[key] <= expected[field]
    summary = {"stage": "development", "code": checksum(Path(__file__)), "protocol": checksum(PROTOCOL),
               "receipt": info, "primary": main, "scope": baseline, "constraints": checks, "comparisons": deltas, "arms": table}
    output.write_text(json.dumps(rounded(summary), indent=2, allow_nan=False) + "\n")
    for name, stats in table.items():
        print(name, stats["strict"]["primary"]["both_right"], stats["literal_correct"], stats["instruction_errors"],
              *(round(stats["all"][p] or 0., 3) for p in ("request_precision", "request_recall", "other_to_ack")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("job")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(DEST / "studies" / args.job, args.out)

import argparse
import json
from pathlib import Path

import numpy as np

from adaptive_s2s.focus_cue import peak
from adaptive_s2s.word_focus import WordFocus, quantize_focus
from scripts.v6_libri_data import CFG, ROOT, WORK, digest
from scripts.v6_libri_features import FEATURES, HEAD, TICKS, group, inventory
from scripts.v6_libri_score import affine, moment, rotate, spans, uncertainty

LOCK = ROOT / "experiments/encoder_v6/listener_focus_protocol.json"
PROTOCOL = json.loads(LOCK.read_bytes())
FIT = PROTOCOL["training"]
DEST = WORK / "listener_focus"
PRIMARY = "listeners"
CONTROL = "expresso"
SHUFFLE = "within_utterance_rotated_listeners"


def check_inputs():
    if (any(digest(LOCK.with_name(name)) != value for name, value in PROTOCOL["inputs"].items())
            or ROOT / PROTOCOL["head"] != HEAD or ROOT / PROTOCOL["encoder"] != TICKS
            or digest(HEAD) != PROTOCOL["head_sha"]):
        raise ValueError("Changed listener study")
    original = WordFocus.load(HEAD, TICKS)
    if original.lag != FIT["lag"]:
        raise ValueError("Alignment changed")
    return original


def without(total, held):
    if total.shape != held.shape or not 0 < held[0, 0] < total[0, 0]:
        raise ValueError("Missing or duplicated held observations")
    return total - held


def fit(head, data):
    weights, bias = affine(data, FIT["penalty"])
    learned = WordFocus(head.width, FIT["slope"] * weights,
                        FIT["slope"] * (bias - FIT["center"]), head.lag)
    w = PROTOCOL["arms"]["blend"]
    blend = WordFocus(head.width, w * learned.weights + (1 - w) * head.weights,
                      w * learned.bias + (1 - w) * head.bias, head.lag)
    return {CONTROL: head, PRIMARY: learned, "blend": blend}


def scores(head, x, valid):
    if len(x) != len(valid) or np.asarray(valid).dtype != bool:
        raise ValueError("Expected an aligned geometry mask")
    votes = 1 / (1 + np.exp(-np.clip(x @ head.weights + head.bias, -50, 50)))
    return np.where(valid, quantize_focus(votes), np.uint8(0))


def at_coverage(y, codes, lengths, budgets):
    n, starts = spans(lengths, len(y))
    if len(codes) != len(y):
        raise ValueError("Changed word count")
    candidates = []
    for start, size in zip(starts, n, strict=True):
        result = peak(codes[start:start + size].tolist())
        if result is None:
            continue
        i, gap = result
        vote = float(y[start + i])
        best = y[start:start + size].max()
        candidates.append((gap, vote, bool(vote > 0 and vote == best)))
    candidates.sort(key=lambda item: -item[0])
    out = {}
    for budget in budgets:
        if not 0 < budget <= len(candidates):
            raise ValueError("Not enough eligible turns")
        subset = candidates[:budget]
        mass = np.asarray([vote for _, vote, _ in subset])
        wins = sum(hit for _, _, hit in subset)
        out[str(budget)] = {
            "calls": budget, "rate": budget / len(n), "among_strongest": wins / budget,
            "mean_vote": float(mass.mean()), "no_vote": int((mass == 0).sum()),
            "majority": int((mass > .5).sum()), "agreement": wins / len(n),
            "min_gap": subset[-1][0],
        }
    return out


def train():
    from scripts.v6_libri_bench import alerts, frozen, matrix, metadata, summarize, verify

    head = check_inputs()
    table, _, meta = inventory()
    groups = group(table)
    arrays = {r: metadata(table, stems) for r, stems in groups.items()}
    previous = json.loads(LOCK.with_name("libri.json").read_bytes())
    for name in ("raw", "alpha157"):
        if verify(groups, meta, name, None) != previous["versions"][name]:
            raise ValueError("Different reader inputs")
    if len(groups) != CFG["speaker_ids"]:
        raise ValueError("Missing reader")

    total = 0.
    for r, (y, _, _, _) in arrays.items():
        total += moment(matrix(r, "alpha157"), y)
    if total[0, 0] != CFG["words"]:
        raise ValueError("Missing annotations")
    candidates = {k: {} for k in (*PROTOCOL["arms"], SHUFFLE)}
    for r, (y, lengths, _, _) in arrays.items():
        x = matrix(r, "alpha157")
        split = fit(head, without(total, moment(x, y)))
        with np.load(FEATURES / "alpha157" / f"{r}.npz", allow_pickle=False) as data:
            expected = data["focus"]
        for key, model in split.items():
            code = scores(model, x, expected > 0)
            if key == CONTROL and not np.array_equal(code, expected):
                raise ValueError("Reference focus bytes differ")
            candidates[key][r] = {"held": code}
        candidates[SHUFFLE][r] = {"held": rotate(candidates[PRIMARY][r]["held"], lengths)}

    _, benchmark = frozen(arrays)
    if benchmark != previous["cues"]:
        raise ValueError("Control gate metrics changed")
    gate = json.loads((ROOT / CFG["frozen_gate_report"]).read_bytes())["calibration"]["arms"]["gap"]
    ratings, sizes = [np.concatenate([values[i] for values in arrays.values()]) for i in (0, 1)]
    tables = {}
    for key, predictions in candidates.items():
        codes = np.concatenate([item["held"] for item in predictions.values()])
        tables[key] = {
            **summarize(groups, arrays, predictions),
            "unchanged_cut": alerts(ratings, codes, sizes, {"gap": gate})["gap"],
            "equal_calls": at_coverage(ratings, codes, sizes, PROTOCOL["diagnostic"]["budgets"]),
        }
    if tables[CONTROL]["unchanged_cut"] != previous["cues"]["decisions"]["gap"]:
        raise ValueError("Control does not replay")
    reference = tables[CONTROL]["by_reader"]
    for values in tables.values():
        values["reader_delta"] = uncertainty(reference, values.pop("by_reader"))
    DEST.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for key, model in fit(head, total).items():
        path = DEST / f"{key}.npz"
        model.save(path, TICKS)
        restored = WordFocus.load(path, TICKS)
        if not np.array_equal(model.weights, restored.weights) or model.bias != restored.bias:
            raise ValueError("Corrupt emphasis projection")
        outputs[key] = digest(path)
    return {
        "protocol": digest(LOCK), "trainer": digest(Path(__file__)), "heads": outputs, "readers": len(groups),
        "turns": len(sizes), "words": len(ratings), "cut": gate["cut"], "reader_loo": tables,
    }


def load_models():
    result = json.loads(LOCK.with_name("listener_focus.json").read_bytes())
    original = check_inputs()
    if (result["protocol"] != digest(LOCK) or result["trainer"] != digest(Path(__file__))
            or set(result["heads"]) != set(PROTOCOL["arms"])):
        raise ValueError("Changed listener projection design")
    models = {}
    for name, sha in result["heads"].items():
        path = DEST / f"{name}.npz"
        if digest(path) != sha:
            raise ValueError("Unexpected listener checkpoint")
        models[name] = WordFocus.load(path, TICKS)
    if (not np.array_equal(models[CONTROL].weights, original.weights)
            or models[CONTROL].bias != original.bias or any(m.lag != original.lag for m in models.values())):
        raise ValueError("Incompatible source projection")
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = train()
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for name, metrics in summary["reader_loo"].items():
        print(name, metrics["held"]["top1_hit"], metrics["unchanged_cut"]["calls"],
              metrics["equal_calls"]["86"]["among_strongest"], flush=True)

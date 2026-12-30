import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import run_v6_licensed_choice as job
from scripts import v6_licensed_choice as choice
from scripts.v6_cache import digest
from scripts.v6_prosem import committed
from scripts.v6_rav_ratings_data import META, write_once

PLAN = job.PLAN.with_name("choice_link_plan.json")
RESULT = PLAN.with_name("choice_validation.json")
SOURCES = {
    "gated": ("wf_readout", "wf/pool/prediction"),
    "guided_medium232": ("listener_reference", "listener_reference/predictions"),
    "small": ("speaker_view", "chunk/speaker_views/prediction"),
    "late": ("wf_readout", "wf/pool/prediction"),
    "pair": ("deep_reader", "deep_voice/pool/predictions"),
}
LABELS = ("neutral", "sad")


def ids(rows):
    packed = json.dumps(
        [r["id"] for r in rows], ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(packed.encode()).hexdigest()


def align(rows, actors):
    speakers = sorted({r["speaker"] for r in rows})
    index = {r["id"]: i for i, r in enumerate(rows)}
    if len(index) != len(rows) or len(speakers) != actors:
        raise ValueError("Invalid CREMA-D inventory")
    selected = np.empty((actors, 2, 2), dtype=np.int64)
    modal = np.empty_like(selected)
    for a, speaker in enumerate(speakers):
        for i, script in enumerate(choice.SCRIPTS):
            for j, voice in enumerate(choice.VOICES):
                key = f"{speaker}_{script}_{voice}_XX"
                if key not in index:
                    raise ValueError("Missing paired recording")
                r = rows[index[key]]
                if (
                    r["speaker"] != speaker
                    or r["sentence_code"] != script
                    or r["label"] != LABELS[j]
                    or r["label_idx"] != 4 + j
                    or r["text"] != choice.WORDS[i] + "."
                ):
                    raise ValueError(
                        "Changed speech identity, target, or reference words"
                    )
                selected[a, i, j] = index[key]
                vote = r["modal_human_label"]
                modal[a, i, j] = LABELS.index(vote) if vote in LABELS else -1
    return selected, modal


def route(values, modes, empty, selected):
    if (
        values.dtype != np.float32
        or values.ndim != 5
        or values.shape != (3, modes, 4, values.shape[3], 8)
        or not np.isfinite(values).all()
        or not 0 <= empty < modes
        or selected.min() < 0
        or selected.max() >= values.shape[3]
    ):
        raise ValueError("Unexpected speaker model logits")
    scores = values[:, empty]
    if not np.all(scores == scores[:, :1]):
        raise ValueError("Single utterance routes must be independent of history order")
    averaged = scores[:, 0, selected].mean(axis=0, dtype=np.float32)
    margin = averaged[..., 5] - averaged[..., 4]
    if not np.isfinite(margin).all():
        raise ValueError("Invalid delivery margin")
    return np.where(np.abs(margin) <= 1e-6, -1, margin > 0).astype(np.int64)


def read_inputs():
    spec = json.loads(PLAN.read_bytes())
    for path, expected in spec["pins"].items():
        if committed(Path(path)) != expected:
            raise ValueError("Changed speech or policy manifest")
    ledger = json.loads(PLAN.with_name("rav_ratings_plan.json").read_bytes())
    if digest(META) != ledger["identity"]["metadata"]:
        raise ValueError("Changed speech metadata")
    p = spec["population"]
    rows = [
        r
        for r in json.loads(META.read_bytes())
        if r["corpus"] == p["corpus"] and r["fold"] == p["fold"]
    ]
    selected, modal = align(rows, p["actors"])
    if (
        len(rows) != p["rows"]
        or selected.size != p["subset"]
        or set(spec["roles"]) != set(SOURCES)
    ):
        raise ValueError("Changed speech subset or encoder roles")
    trajectory = None
    routes = {}
    bindings = {}
    for arm, (study, subdir) in SOURCES.items():
        prior = json.loads(PLAN.with_name(study + "_plan.json").read_bytes())
        pred = json.loads(PLAN.with_name(study + "_predictions.json").read_bytes())
        traj = pred["trajectory"]["cremad"]
        if trajectory is None:
            trajectory = traj
        if (
            trajectory != traj
            or traj["ids"] != ids(rows)
            or traj["n"] != len(rows)
            or traj["speakers"] != len(selected)
        ):
            raise ValueError("Prediction rows do not match the speech manifest")
        if study == "listener_reference":
            modes = prior["conditions"]
        else:
            modes = prior["training" if study == "speaker_view" else "selection"][
                "names"
            ]
        if modes.count("empty") != 1:
            raise ValueError("Missing empty-history calibration")
        path = job.ROOT.parent / subdir / f"{arm}.cremad.npz"
        record = pred["arrays"][arm]["cremad"]
        if digest(job.regular(path)) != record["sha"]:
            raise ValueError("Unsealed acoustic predictions")
        with np.load(path, allow_pickle=False) as f:
            logits = f["logits"]
        if list(logits.shape) != record["shape"] or logits.shape[3] != len(rows):
            raise ValueError("Different speech geometry")
        routes[arm] = route(logits, len(modes), modes.index("empty"), selected)
        bindings[arm] = {"sha": record["sha"], "empty": modes.index("empty")}
    return (
        routes,
        modal,
        {
            "trajectory": trajectory,
            "selection": ids([rows[i] for i in selected.flatten()]),
            "arrays": bindings,
        },
    )


def paired(scores, routes):
    prompts, lookup = choice._panel()
    valid, _ = choice._copy(prompts)
    weights = choice._bootstrap(len(routes["gated"]))

    def rates(matrix, codes):
        actions = (matrix > 0).astype(np.int8)
        choices = np.where(
            valid[np.arange(len(valid)), actions], actions, choice.INVALID_FRAME
        )
        return choice._measure(choice._play(choices, lookup, codes))[1]

    top = rates(scores["attention"], routes["gated"])

    def delta(observed):
        diff = top - observed
        low, high = np.quantile(
            weights @ diff / len(diff), choice.BOOT["interval"], axis=0
        )
        return {
            key: {"delta": float(value), "low": float(lo), "high": float(hi)}
            for key, value, lo, hi in zip(
                choice.BOOT["rates"], diff.mean(axis=0), low, high, strict=True
            )
        }

    return {
        "encoders": {
            name: delta(rates(scores["attention"], route))
            for name, route in routes.items()
            if name != "gated"
        },
        "scorers": {
            name: delta(rates(matrix, routes["gated"]))
            for name, matrix in scores.items()
            if name != "attention"
        },
    }


def grade(scores, routes, modal):
    report = choice.evaluate(scores, routes)
    between = paired(scores, routes)
    primary = report["scorers"]["attention"]["encoders"]["gated"]
    checks = {
        **{
            "above_" + control: primary["contrasts"][control]["strict4"]["low"] > 0
            for control in ("swapped", "words_swapped", "ingress_neutral")
        },
        **{
            "above_" + baseline: between["encoders"][baseline]["strict4"]["low"] > 0
            for baseline in ("guided_medium232", "small")
        },
        "override": primary["observed"]["metrics"]["exception"]["rate"] >= 0.875,
        "valid": report["copy"]["invalid_surfaces"] == 0,
    }
    return {
        "result": report,
        "paired": between,
        "gate": {"passed": all(checks.values()), "checks": checks},
        "listener_check": {
            "n": modal.size,
            "modal_outside_pair": int((modal < 0).sum()),
            "acted_matches_modal": int((modal == np.arange(2)).sum()),
            "route_matches_modal": {
                k: int(((r == modal) & (modal >= 0)).sum()) for k, r in routes.items()
            },
        },
    }


def freeze(run):
    if job.PRED.exists() or RESULT.exists():
        raise FileExistsError("Existing choice result")
    committed(PLAN)
    proof, _ = job.verified(run)
    write_once(job.PRED, proof)
    print("sealed", run, proof["complete_sha"])


def score():
    pin = committed(job.PRED)
    saved = json.loads(job.PRED.read_bytes())
    proof, scores = job.verified(saved["job"])
    if proof != saved:
        raise ValueError("Prediction receipt mismatch")
    sources = {
        str(p): committed(p)
        for p in (
            PLAN,
            Path("scripts/v6_choice_report.py"),
            Path("tests/test_v6_choice_report.py"),
        )
    }
    routes, modal, link = read_inputs()
    return {
        "predictions": pin,
        "sources": sources,
        "speech": link,
        **grade(scores, routes, modal),
    }


def main():
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze")
    g.add_argument("--score", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        return freeze(args.freeze)
    report = score()
    if args.score:
        write_once(RESULT, report)
    else:
        committed(RESULT)
        if json.loads(RESULT.read_bytes()) != report:
            raise ValueError("Choice replay mismatch")
    print("verified" if args.verify else "scored", report["gate"], digest(RESULT))


if __name__ == "__main__":
    main()

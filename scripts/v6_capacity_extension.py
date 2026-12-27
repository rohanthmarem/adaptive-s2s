import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from scripts.v6_capacity import BASE, EXTRA, REPORTS, SEEDS, SPEC, digest, paired, tuned
from scripts.v6_paper_lineage import DISTILL, proof

PRUNE = REPORTS / "pruning_protocol.json"
REPORT = REPORTS / "pruning.json"


@dataclass(frozen=True)
class Arm:
    name: str
    source: str
    shape: tuple[int, int]
    frozen: int


def design(kind):
    if kind == "prune":
        cfg = json.loads(PRUNE.read_bytes())
        ft = cfg["fine_tune"]
        pair = tuple(
            Arm(ft[source], source, (cfg["width"], cfg["layers"]), ft["frozen_layers"])
            for source in ("prune232", "prefix232")
        )
        reference = ft["reference"]
        protocol = PRUNE
    elif kind == "distill":
        cfg = json.loads(DISTILL.read_bytes())
        ft = cfg["comparisons"]["local"]
        arch = cfg["continuation"]
        pair = tuple(
            Arm(
                source.replace("232", "_medium232"),
                source,
                (arch["width"], arch["layers"]),
                ft["frozen"],
            )
            for source in cfg["comparisons"]["primary"]
        )
        reference = ft["recipe"]
        protocol = DISTILL
    else:
        raise ValueError("Unknown experiment")
    if (
        cfg["index_sha"] != SPEC["index_sha"]
        or ft["seeds"] != SEEDS
        or reference != EXTRA["development"]["arms"][0]
        or len(pair) != 2
    ):
        raise ValueError("Development protocol mismatch")
    return protocol, *pair


def check_pruning(spec, report, arm, sha):
    route = report["routes"][spec["paths"][arm.source]]
    if (
        report["protocol"] != digest(PRUNE)
        or sha != report["exports"][arm.source]["sha"]
        or len(route) != spec["layers"]
        or route != sorted(set(route))
        or not 0 <= route[0] <= route[-1] < spec["initial_layers"]
    ):
        raise ValueError("Unverified pruning artifact")


def same_training(left, right):
    for settings, meta, _ in (left, right):
        if (
            meta["params"] > BASE["deployment"]["max_parameters"]
            or settings != left[0]
            or meta["fingerprint"] != left[1]["fingerprint"]
        ):
            raise ValueError("Noncomparable development run")


def run(work, kind):
    protocol, main, control = design(kind)
    cfg = json.loads(protocol.read_bytes())
    distill = json.loads(DISTILL.read_bytes())
    data = json.loads(Path(BASE["split_source"]).read_text())
    rows = [r for r in data if r["fold"] in BASE["speaker_disjoint"]["development"]]
    ref = Arm(
        EXTRA["development"]["arms"][0],
        distill["reference"],
        (320, 9),
        EXTRA["development"]["frozen_layers"][0],
    )
    if cfg.get("parent_sha", distill["target"]) != digest(
        work / distill["teacher"] / "pretrained.pt"
    ):
        raise ValueError("Changed teacher weights")
    by_arm = {}
    for arm in (ref, control, main):
        parent = work / arm.source
        original = digest(parent / "pretrained.pt")
        if arm == ref:
            if original != distill["initial"]:
                raise ValueError("Baseline changed")
        elif protocol == DISTILL:
            if (
                proof(parent, json.loads((parent / "pretraining.json").read_text()))
                != original
            ):
                raise ValueError("Continuation changed")
        else:
            check_pruning(cfg, json.loads(REPORT.read_bytes()), arm, original)
        by_arm[arm] = tuned(
            work,
            arm.name,
            work / (arm.name + "_dev"),
            arm.frozen,
            rows,
            arm.shape,
            original,
        )
        same_training(by_arm[ref], by_arm[arm])
    if (
        by_arm[main][1]["params"] != by_arm[control][1]["params"]
        or by_arm[ref][0]["recipe"]["listener_weight"]
        != EXTRA["development"]["listener_weight"]
    ):
        raise ValueError("Capacity or training mismatch")
    comparisons = {}
    for role, baseline in (("primary", control), ("secondary", ref)):
        result = paired(
            rows, by_arm[baseline][2], by_arm[main][2], BASE["paper_style"]["seed"]
        )
        comparisons[role] = {
            "reference": baseline.name,
            "candidate": main.name,
            "scores": result,
        }
    return {
        "split": "validation",
        "seeds": SEEDS,
        "protocol": digest(protocol),
        "aggregation": "mean_seed_correctness",
        "resampling": "paired_speakers_within_corpus",
        "arms": {k.name: v[1] for k, v in by_arm.items()},
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["prune", "distill"])
    parser.add_argument("--work", type=Path, default=Path("out/encoder_v6"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run(args.work, args.kind)
    path = args.out or REPORTS / ("capacity_" + args.kind + ".json")
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    for item in report["comparisons"].values():
        print(item["reference"], item["scores"]["mean"])

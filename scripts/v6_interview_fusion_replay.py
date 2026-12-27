import json
import math

import numpy as np

from scripts.v6_interview_fusion_data import EXP, checked, require
from scripts.v6_interview_fusion_model import product

PROTOCOL = EXP / "interview_fusion_replay.json"
ARCHIVE = EXP / "interview_fusion_initial.json"
REPLAY = json.loads(PROTOCOL.read_bytes())


def arithmetic_probe():
    spec = REPLAY["arithmetic_probe"]
    rng = np.random.default_rng(spec["seed"])
    rows = []
    for m, k, n in spec["shapes"]:
        left = rng.normal(size=(m, k))
        right = rng.normal(size=(k, n))
        if k >= m:
            left = left.T.copy().T
        else:
            right = right.T.copy().T
        expected = np.array(
            [
                [
                    math.fsum(
                        float(a) * float(b) for a, b in zip(row, col, strict=True)
                    )
                    for col in right.T
                ]
                for row in left
            ]
        )
        report = {"shape": [m, k, n], "matmul_mismatches": 0, "direct_mismatches": 0}
        for _ in range(spec["iterations"]):
            for name, computed in (
                ("matmul", left @ right),
                ("direct", product(left, right)),
            ):
                delta = np.abs(expected - computed)
                if np.max(delta) > spec["atol"] or not np.isfinite(computed).all():
                    report[name + "_mismatches"] += 1
                    if name + "_example" not in report:
                        index = np.unravel_index(delta.argmax(), delta.shape)
                        report[name + "_example"] = {
                            "scalar": float(expected[index]),
                            "observed": float(computed[index]),
                        }
        rows.append(report)
    return {
        "numpy": np.__version__,
        "blas": np.__config__.CONFIG["Build Dependencies"]["blas"]["name"],
        "spec": spec,
        "products": rows,
    }


def comparison(current):
    initial = json.loads(checked(ARCHIVE, REPLAY["initial_sha256"]).read_bytes())[
        "results"
    ]
    require(initial["inputs"] == current["inputs"], "Input drift")
    old = initial["forecast_sha256_rounded_10"]
    new = current["forecast_sha256_rounded_10"]
    require(set(old) == set(new), "Forecast arm drift")
    changes = {}
    for name, entry in initial["ordinal"].items():
        arms = current["ordinal"][name]["arms"]
        changes[name] = {
            arm: arms[arm]["score"] - value["score"]
            for arm, value in entry["arms"].items()
            if arms[arm]["score"] != value["score"]
        }
    return {
        "initial_sha256": REPLAY["initial_sha256"],
        "selections_unchanged": initial["selection"] == current["selection"],
        "probability_or_rank_hashes_changed": [
            k for k, v in old.items() if v != new[k]
        ],
        "ordinal_score_changes": changes,
        "confusions_changed": [
            k
            for k, v in initial["classification"]["pooled"].items()
            if v["confusion_true_by_predicted"]
            != current["classification"]["pooled"][k]["confusion_true_by_predicted"]
        ],
    }

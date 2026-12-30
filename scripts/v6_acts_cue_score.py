from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from scripts import v6_acts_cue as cue
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once
from scripts.v6_tone_memory_data import HELD, VOICES

PLAN = Path("experiments/encoder_v6/acts_cue_plan.json")
OUTPUT = PLAN.with_name("acts_cue_score.json")


def _indices(inventory):
    actors = sorted(inventory.actors)
    probes = inventory.probes
    expected = list(product(actors, HELD, VOICES))
    index = {row.key: i for i, row in enumerate(probes)}
    if (
        inventory.split != "cremad"
        or len(actors) != 18
        or len(set(actors)) != 18
        or len(probes) != len(expected)
        or set(index) != set(expected)
    ):
        raise ValueError("Expected the complete P49 two-script panel")
    return np.array([index[key] for key in expected]).reshape(18, 2, 2)


def _measure(p, valid):
    neutral = (p[:, :, 0] < 0.5) & valid[:, :, 0]
    sad = (p[:, :, 1] > 0.5) & valid[:, :, 1]
    strict = neutral & sad
    complete = valid.all(axis=2)
    gap = p[:, :, 1] - p[:, :, 0]
    concordance = ((gap > 0) + 0.5 * (gap == 0)) * complete
    brier = np.mean((p - np.array([0.0, 1.0])) ** 2) if valid.all() else None
    return {
        "strict_pairs": int(strict.sum()),
        "correct": int(neutral.sum() + sad.sum()),
        "neutral_recall": float(neutral.mean()),
        "sad_recall": float(sad.mean()),
        "accuracy": float((neutral.mean() + sad.mean()) / 2),
        "ties": int(((p == 0.5) & valid).sum()),
        "abstentions": int((~valid).sum()),
        "concordance": float(concordance.mean()),
        "gap": float(gap.mean()) if complete.all() else None,
        "brier": None if brier is None else float(brier),
    }, strict.mean(axis=1)


def _contrast(diff, resamples):
    low, high = np.percentile(diff[resamples].mean(axis=1), [2.5, 97.5])
    return {
        "delta": float(diff.mean()),
        "ci95": [float(low), float(high)],
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
    }


def evaluate(bank, probs):
    index = _indices(bank.inventory)
    code = bank.code
    if (
        set(probs) != set(cue.ARMS)
        or code.shape != (index.size,)
        or code.dtype != np.int8
        or not np.isin(code, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid delivery arms or hard-cue code")
    arms, actors = {}, {}
    for arm, p in probs.items():
        if (
            p.shape != code.shape
            or p.dtype != np.float32
            or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))
        ):
            raise ValueError("Invalid probability")
        arms[arm], actors[arm] = _measure(
            p[index].astype(np.float64), np.ones(index.shape, bool)
        )
    hard = code[index]
    arms["hard"], actors["hard"] = _measure(
        np.maximum(hard, 0).astype(np.float64), hard >= 0
    )
    n = len(index)
    draws = np.random.default_rng(cue.SEED + 1).integers(n, size=(20000, n))
    contrasts = {
        arm: _contrast(actors["matched"] - actors[arm], draws)
        for arm in ("small", "wide", "shuffled", "hard")
    }
    passed = actors["matched"].mean() >= 0.5 and all(
        contrasts[k]["ci95"][0] > 0 for k in ("shuffled", "hard")
    )
    return {
        "speakers": n,
        "pairs": index.size // 2,
        "clips": index.size,
        "arms": arms,
        "contrasts": contrasts,
        "passed": bool(passed),
    }


def result():
    from scripts import v6_factor_choice_capture as capture
    from scripts import v6_factor_choice_run as run
    from scripts import v6_tone_memory_fit as fit
    from scripts import v6_tone_memory_inputs as inputs

    pred, panels = run.frozen_predictions()
    receipt, text, state = run.frozen_fit()
    plan = committed(PLAN)
    if (
        plan["study"] != "P57A"
        or plan["models"] != cue.ARMS
        or plan["encoding"]["seed"] != cue.SEED
        or any(sha(Path(name)) != digest for name, digest in plan["source"].items())
    ):
        raise ValueError("Changed cue protocol or source")
    bank = inputs.load_bank("cremad")
    if (
        fit.bank_hash(bank) != pred["held_bank"]
        or bank.coverage() != pred["held_coverage"]
    ):
        raise ValueError("Unexpected speech bank")
    replay, joins = capture.replay(
        text, run._pack(receipt["training"]), bank, lambda x: cue.predict(state, x)
    )
    if (
        joins != pred["joins"]
        or fit.fingerprint(capture.flatten(replay)) != pred["arrays"]
        or fit.fingerprint(capture.flatten(panels)) != pred["arrays"]
    ):
        raise ValueError("Cue replay no longer produces the sealed P57 decisions")
    x, valid = bank.arm("absolute")
    if not valid.all():
        raise ValueError("Missing terminal recording")
    probs = cue.predict(state, x)
    return {
        "study": "P57A",
        "target": plan["target"],
        "plan": sha(PLAN),
        "scorer": sha(Path("scripts/v6_acts_cue_score.py")),
        "implementation": sha(Path("scripts/v6_acts_cue.py")),
        "fit": sha(run.FIT),
        "predictions": sha(run.PRED),
        "state": fit.fingerprint(state),
        "posterior": fit.fingerprint(probs),
        "scope": plan["evaluation"]["claim_boundary"],
        **evaluate(bank, probs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("score", "verify"))
    args = parser.parse_args()
    if args.stage == "score" and OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    record = result()
    if args.stage == "score":
        write_once(OUTPUT, record)
    elif committed(OUTPUT) != record:
        raise ValueError("P57A score drift")
    print(
        args.stage,
        record["posterior"],
        record["passed"],
        record["arms"]["matched"]["strict_pairs"],
    )


if __name__ == "__main__":
    main()

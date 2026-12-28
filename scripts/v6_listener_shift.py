import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_s2s import logit_shift as shift
from scripts import v6_mcae as mandarin
from scripts import v6_mcae_predict as mandarin_scores
from scripts import v6_speaker_history as history
from scripts import v6_subesco as bengali
from scripts import v6_subesco_predict as bengali_scores
from scripts.v6_cache import digest
from scripts.v6_italian_predict import seven
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = Path("experiments/encoder_v6/listener_shift_plan.json")
SPEC = json.loads(PLAN.read_bytes())
LOCK = PLAN.with_name("listener_shift_predictions.json")
RESULT = PLAN.with_name("listener_shift_test.json")
DATA = {
    "subesco": (bengali, bengali_scores, bengali.ARCHIVE_LOCK),
    "mcae": (mandarin, mandarin_scores, mandarin.LOCK),
}
FILES = (
    "src/adaptive_s2s/logit_shift.py",
    "scripts/v6_listener_shift.py",
    "scripts/v6_listener_shift_score.py",
    "scripts/v6_speaker_history.py",
    "scripts/v6_italian_predict.py",
    "scripts/v6_exits_report.py",
)


def fingerprint(a):
    return hashlib.sha256(a.astype("<f8", copy=False).tobytes()).hexdigest()


def sections(names, parse, design):
    actors = np.asarray([parse(n).actor for n in names])
    ids, who = np.unique(actors, return_inverse=True)
    if len(names) != design["n"] or len(ids) != design["actors"] or len(names) != len(set(names)):
        raise ValueError("Wrong calibration inventory")
    return who


def inventory():
    cfg = SPEC["transform"]
    if (
        committed(PLAN) != SPEC
        or cfg["weight"] != 1
        or set(DATA) != set(SPEC["corpora"])
        or SPEC["seeds"] != history.SPEC["seeds"]
    ):
        raise ValueError("Changed score bank or locked correction")
    grid = {}
    sources = {}
    for i, (d, (data, scores, lock)) in enumerate(DATA.items()):
        design = SPEC["corpora"][d]
        if digest(lock) != design["prediction_digest"]:
            raise ValueError("Unexpected prediction bank")
        bank = scores.verified()
        names, _ = data.manifest()
        who = sections(names, data.parse, design)
        (other,) = (k for k in DATA if d != k)
        rows = shift.calibration_rows(
            who, SPEC["corpora"][other]["n"], cfg["draws"], cfg["random_seed"] + i
        )
        grid[d] = who, rows, other, bank["models"]
        sources[d] = {
            "speakers": history.sha(who.tolist()),
            "indices": {
                k: hashlib.sha256(x.astype("<i4").tobytes()).hexdigest()
                for k, x in rows._asdict().items()
            },
            "n": len(who),
            "input_order": digest(data.INDEX),
            "bank": digest(lock),
        }
    return grid, sources


def logits(d, model, grid):
    bank = DATA[d][1].BANK
    source = bank / (model + ".npz")
    if digest(source) != grid[d][3][model]:
        raise ValueError("Wrong model file")
    with np.load(source, allow_pickle=False) as raw:
        array = shift.check_logits(raw["listener"])
    if len(array) != len(grid[d][0]):
        raise ValueError("Panel size mismatch")
    return array


def development(x, parts):
    positions = np.concatenate([z["where"] for z in parts.values()])
    if (
        len(parts) != 3
        or not np.array_equal(np.sort(positions), np.arange(len(x)))
        or any(not len(z["where"]) for z in parts.values())
    ):
        raise ValueError("Development domains must partition the score bank")
    return shift.domain_anchor([seven(x[z["where"]]) for z in parts.values()])


def forecast(grid):
    parts = history.panel(True)
    paths = history.checkpoints()
    for arm in SPEC["arms"]:
        for seed in SPEC["seeds"]:
            model = arm + "." + str(seed)
            scores, origin, chart = history.development(arm, seed, paths)
            history.verify_cost(scores, parts, chart)
            anchor = development(scores, parts)
            bank = {k: logits(k, model, grid) for k in grid}
            for d, (who, rows, other, _) in grid.items():
                adjusts = shift.corrections(bank[d], bank[other], anchor, rows, who)
                if list(adjusts) != SPEC["controls"]:
                    raise ValueError("Changed control grid")
                yield (
                    d,
                    arm,
                    model,
                    bank[d],
                    adjusts,
                    {
                        "development": origin,
                        "anchor": fingerprint(anchor),
                        "offsets": {k: fingerprint(x) for k, x in adjusts.items()},
                    },
                )


def sealed(adjustments, expected):
    seen = set()
    for d, arm, model, x, offsets, ticket in adjustments:
        key = d + "/" + model
        if key in seen or ticket != expected.get(key):
            raise ValueError("Changed calibration score or pool")
        seen.add(key)
        yield d, arm, model, x, offsets
    if set(expected) != seen:
        raise ValueError("Missing adjusted bank")


def contract(sources):
    return {"source": sources, "plan": digest(PLAN), "code": {p: digest(Path(p)) for p in FILES}}


def freeze():
    grid, sources = inventory()
    manifest = contract(sources)
    records = {d + "/" + m: ticket for d, _, m, _, _, ticket in forecast(grid)}
    if (
        len(records) != len(DATA) * len(SPEC["arms"]) * len(SPEC["seeds"])
        or contract(sources) != manifest
    ):
        raise ValueError("Incomplete model grid")
    write_once(LOCK, manifest | {"records": records})
    print("model banks", len(records), "controls", len(SPEC["controls"]))


def verified():
    lock = committed(LOCK)
    grid, sources = inventory()
    if lock != contract(sources) | {"records": lock["records"]}:
        raise ValueError("Inputs or archive sources changed")
    return grid, sealed(forecast(grid), lock["records"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "verify"])
    if parser.parse_args().stage == "freeze":
        freeze()
    else:
        _, banks = verified()
        print("verified", sum(1 for _ in banks))

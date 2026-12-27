import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import v6_packet_gate as gate
from scripts.v6_cache import digest
from scripts.v6_continuous_score import restore, write_once
from scripts.v6_packet_fit import Router, normalized_router, objectives, train_router
from scripts.v6_packet_methods import LEARNED, PLAN, TUNE, thresholds


def stamp():
    return {
        "gate": digest(gate.GATE),
        "fit": digest(Path("scripts/v6_packet_fit.py")),
        "selection": digest(Path(__file__)),
    }


def best(rows):
    values = [row["validation"]["macro"] for row in rows]
    if not values or not np.isfinite(values).all():
        raise ValueError("Invalid router selection scores")
    return int(np.argmax(values))


def checkpoint(arm, method):
    return gate.ROOT / arm / (method + ".pt")


def restore_router(arm, head, method, locked):
    if method not in LEARNED or arm not in gate.HEADS:
        raise ValueError("Unsupported learned router")
    path = checkpoint(arm, method)
    if locked["sha"] != digest(path):
        raise ValueError("Changed router weights")
    router = Router(len(head.center))
    router.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return normalized_router(head, router.eval())


def tune(arm, record, pilot):
    training = gate.development(record, "train")
    validation = gate.development(record, "validation")
    if (
        {t.team for t in training} & {t.team for t in validation}
        or pilot["dev"] != record["dev"]
    ):
        raise ValueError("Invalid packet split")
    head = restore(record)
    dev = list(gate.inputs(head, validation, "validation"))
    train = list(gate.inputs(head, training, "train"))
    selected = {}
    for method, cuts in thresholds(train).items():
        rows = [
            {
                "quantile": q,
                "threshold": c,
                "validation": gate.metrics(head, validation, dev, method, threshold=c),
            }
            for q, c in zip(TUNE["quantiles"], cuts, strict=True)
        ]
        selected[method] = {"curve": rows, "selected": best(rows)}
        print(arm, method, rows[best(rows)]["validation"]["macro"], flush=True)
    directory = gate.ROOT / arm
    directory.mkdir(parents=True, exist_ok=True)
    outcome = {
        "sources": stamp(),
        "arm": arm,
        "dev": record["dev"],
        "train": record["train"],
        "methods": selected,
    }
    if pilot["allow_fit"]:
        costs, stats = objectives(train, head)
        outcome["posterior"] = stats
        matrices = {s.name: s.hidden for s in train}
        for method in LEARNED:
            def evaluate(router):
                return gate.metrics(head, validation, dev, method, router=router)

            info, state = train_router(head, method, matrices, costs, evaluate)
            path = checkpoint(arm, method)
            temporary = path.with_suffix(".tmp")
            torch.save(state, temporary)
            if path.exists() and digest(path) != digest(temporary):
                raise ValueError("Refusing to replace prior training result")
            temporary.replace(path)
            selected[method] = {**info, "sha": digest(path), "selected": best(info["curve"])}
    write_once(directory / "selection.json", outcome)


def validate(row, arm, record, pilot):
    methods = set(TUNE["threshold_methods"])
    if pilot["allow_fit"]:
        methods.update(LEARNED)
    if (
        row["sources"] != stamp()
        or row["arm"] != arm
        or row["dev"] != record["dev"]
        or row["train"] != record["train"]
        or set(row["methods"]) != methods
    ):
        raise ValueError("Mismatched packet training run")
    for name, state in row["methods"].items():
        curve = state["curve"]
        if state["selected"] != best(curve):
            raise ValueError("Invalid development winner")
        if name in LEARNED:
            if (
                state["sha"] != digest(checkpoint(arm, name))
                or state["epoch"] != 1 + state["selected"]
                or len(curve) != PLAN["fit"]["epochs"]
                or [v["epoch"] for v in curve] != list(range(1, len(curve) + 1))
                or not np.isfinite([v["distortion"] for v in curve]).all()
            ):
                raise ValueError("Invalid epoch or weights")
        elif (
            [v["quantile"] for v in curve] != TUNE["quantiles"]
            or not np.isfinite([v["threshold"] for v in curve]).all()
        ):
            raise ValueError("Invalid calibration grid")


def policies(arm, head, row):
    config = {key: {} for key in PLAN["methods"] if key not in LEARNED}
    for name, state in row["methods"].items():
        if name in LEARNED:
            config[name] = {"router": restore_router(arm, head, name, state)}
        else:
            config[name] = {"threshold": state["curve"][state["selected"]]["threshold"]}
    return config


def freeze(records, pilots):
    results = {}
    for arm, record in records.items():
        row = json.loads((gate.ROOT / arm / "selection.json").read_bytes())
        validate(row, arm, record, pilots[arm])
        head = restore(record)
        val = gate.development(record, "validation")
        inputs = list(gate.inputs(head, val, "validation"))
        methods = policies(arm, head, row)
        for name, state in row["methods"].items():
            replay = gate.metrics(head, val, inputs, name, **methods[name])
            if replay != state["curve"][state["selected"]]["validation"]:
                raise ValueError(f"Could not replay {arm} {name}")
        results[arm] = row
        print("verified", arm, len(methods), flush=True)
    write_once(gate.DEVELOPMENT, {"files": stamp(), "arms": results})


def selected():
    records = gate.sources()
    pilots = gate.verification()
    lock = gate.committed(gate.DEVELOPMENT)
    if lock["files"] != stamp() or set(lock["arms"]) != set(records):
        raise ValueError("Selection changed after development")
    for arm, record in records.items():
        validate(lock["arms"][arm], arm, record, pilots[arm])
    return records, lock["arms"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=[*PLAN["backbones"], "freeze"])
    step = parser.parse_args().step
    torch.set_num_threads(1)
    records = gate.sources()
    pilots = gate.verification()
    if step == "freeze":
        freeze(records, pilots)
    else:
        arm = step + "_" + PLAN["head"]
        tune(arm, records[arm], pilots[arm])


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from inkling_duplex import action_seed as seeds
from scripts import v6_long_speech_readout as speech
from scripts import v6_native_code_data as source
from scripts import v6_native_code_map as mapping
from scripts import v6_reply_data as replies
from scripts.v6_nv_hold import write_once

ps = source.ps
corpus = source.corpus
audio = source.audio
pool = mapping.wf.pool
ROOT = corpus.ROOT / "action_seed"
PLAN = source.DESIGN.with_name("action_seed_plan.json")
INPUTS = PLAN.with_name("action_seed_inputs.json")
PRED = PLAN.with_name("action_seed_predictions.json")
RESULT = PLAN.with_name("action_seed_validation.json")
HERE = Path("scripts/v6_action_seed_data.py")
CORE = Path("src/inkling_duplex/action_seed.py")
CFG = json.loads(PLAN.read_bytes())
PARTS = ("train", "val")
WORDS = ROOT / "initial.npz"
ROUTES = ROOT / "local.npz"


def protocol():
    parent = source.protocol()
    if (
        source.read(PLAN) != CFG
        or CFG["split"] != list(PARTS)
        or CFG["training"]["arms"] != list(seeds.ARMS)
        or CFG["validation"]["arms"] != [*seeds.ARMS, "untrained", "zero"]
        or CFG["labels"] != list(seeds.AFFECTS)
        or CFG["cohort"] != {k: parent["cohort"][k] for k in PARTS}
        or CFG["training"]["examples"] != parent["training"]["examples"]
        or CFG["backbone"] != parent["backbone"]
        or CFG["decoding"] != parent["decoding"]
        or CFG["initialization"]["rotate"] != [1, 2, 3, 4, 0]
        or any(ps.committed(Path(name)) != value for name, value in CFG["pins"].items())
    ):
        raise ValueError("Changed initialization trial")
    return {str(p): ps.committed(p) for p in (PLAN, HERE, CORE)}


def settings():
    return {k: CFG[k] for k in ("study", "labels", "training", "backbone", "decoding")} | {
        "rotate": CFG["initialization"]["rotate"]
    }


def initializers(encode):
    init = CFG["initialization"]
    return seeds.tokens(init["units"], encode, init["random_seed"]).numpy()


def keys(clips):
    scripts, rows = np.unique([c["script_id"] for c in clips], return_inverse=True)
    codes = np.array([seeds.AFFECTS.index(c["delivery"]) for c in clips], np.int64)
    if not len(scripts) or any(c["split"] != "val" for c in clips):
        raise ValueError("Expected validation clips")
    return rows.astype(np.int64), codes


def roll(rows):
    if (
        rows.ndim != 1
        or not len(rows)
        or rows.dtype.kind not in "iu"
        or not np.array_equal(np.unique(rows), np.arange(len(np.unique(rows))))
    ):
        raise ValueError("Expected contiguous scenario indices")
    return mapping.permutation(rows)


def select(clips, rows, order):
    index = {r["path"]: r for r in rows}
    positions = {k: i for i, k in enumerate(order)}
    paths = [c["audio_path"] for c in clips]
    if (
        not clips
        or len(set(paths)) != len(paths)
        or len(index) != len(rows)
        or len(positions) != len(order)
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Nonunique development join")
    selected = []
    for c in clips:
        row = index.get(c["audio_path"])
        if (
            row is None
            or c["split"] != "val"
            or row["corpus"] != "cremad"
            or row["fold"] != 4
            or row["speaker"] != c["speaker"]
            or row["id"] not in positions
        ):
            raise ValueError("Expected a unique matching validation speaker")
        selected.append(positions[row["id"]])
    return np.array(selected, dtype=np.int64)


def anonymous(part, stamp, panel, expected):
    if part not in PARTS or corpus.fingerprint(panel) != stamp["inputs"][part]["order"]:
        raise ValueError("Unverified language partition")
    language = source.source_language(stamp, part)
    values = source.unique_pairs(panel["clips"], language)
    record = source.inventory(part, values, False)
    if (
        record != expected["files"][part]
        or [len(values["codes"]), len(values["pairs"])] != CFG["training"]["examples"][part]
    ):
        raise ValueError("Different language examples")
    return record


@torch.inference_mode()
def acoustics(panel):
    clips = panel["clips"]
    rows, _, _ = pool.source.selection()
    order = pool.committed_order()
    if order != [rows[i]["id"] for i in pool.source.indices(rows, pool.DEV)]:
        raise ValueError("Changed speaker order")
    indices = select(clips, rows, order)
    positions, truth = keys(clips)
    routes = {"rows": positions, "oracle": truth, "donors": roll(positions)}
    prior = source.read(pool.INPUTS)
    if prior["original"] != source.read(pool.existing.INPUTS):
        raise ValueError("Gated and wide anchor populations differ")
    base = pool.existing.development()
    selected = {k: base[k][indices] for k in speech.layout("wide")}
    del base
    bank, receipt = pool.collect(pool.DEV, "wf")
    if receipt != prior["parts"]["wf"] or any(
        pool.audio.src.array_hash(v) != prior["hashes"][k] for k, v in bank.items()
    ):
        raise ValueError("Changed development audio")
    selected.update({key: values[indices] for key, values in bank.items()})
    del bank
    for name in ("gated", "wide"):
        bases, power, heads = speech.resolve(name)
        x = speech.vectors(selected, speech.layout(name), bases, power)
        z = speech.logits(x, heads).transpose(1, 0, 2).copy()
        routes[name] = mapping.classify(z)
    return routes


def archive(path, values, build):
    if build:
        audio.publish(path, values)
    key = ps.digest(path)
    restored = audio.load(path, key)
    if set(restored) != set(values) or any(
        v.dtype != np.int64 or v.dtype != restored[k].dtype or not np.array_equal(v, restored[k])
        for k, v in values.items()
    ):
        raise ValueError("Changed initialization or routing")
    return {"sha": key, "file": path.name, "shapes": {k: list(v.shape) for k, v in values.items()}}


def prepare(build=False):
    if build and any(p.exists() for p in (INPUTS, PRED, RESULT)):
        raise ValueError("Inputs already frozen")
    trace = protocol()
    stamp = corpus.read("inputs")
    previous = source.read(source.INPUTS)
    if (
        stamp["tokenizer"] != replies.qd.vocabulary_pins()
        or ps.digest(corpus.META) != stamp["folds"]
        or previous["language"] != ps.committed(corpus.receipt("inputs"))
    ):
        raise ValueError("Changed source vocabulary or actor assignments")
    panels = corpus.panels()
    files = {part: anonymous(part, stamp, panels[part], previous) for part in PARTS}
    _, encode, stops = replies.tokenizer()
    if stops != previous["stops"] or stops != stamp["stops"]:
        raise ValueError("Unexpected vocabulary stops")
    init = archive(WORDS, {"ids": initializers(encode)}, build)
    routes = archive(ROUTES, acoustics(panels["val"]), build)
    result = {
        "trace": trace,
        "design": trace[str(PLAN)],
        "files": files,
        "stops": stops,
        "initial": init,
        "local": routes,
        "tokenizer": stamp["tokenizer"],
        "parent": ps.committed(source.INPUTS),
    }
    if trace != protocol():
        raise ValueError("Inputs changed during initialization")
    if build:
        write_once(INPUTS, result)
    elif result != source.read(INPUTS):
        raise ValueError("Cannot reproduce action inputs")
    return result


def frozen():
    result = source.read(INPUTS)
    prior = source.read(source.INPUTS)
    if (
        result["trace"] != protocol()
        or result["design"] != ps.committed(PLAN)
        or result["parent"] != ps.committed(source.INPUTS)
        or result["stops"] != prior["stops"]
        or result["tokenizer"] != replies.qd.vocabulary_pins()
        or result["files"] != {part: prior["files"][part] for part in PARTS}
        or any(
            path.name != item["file"] or path.is_symlink() or ps.digest(path) != item["sha"]
            for path, item in [
                (WORDS, result["initial"]),
                (ROUTES, result["local"]),
                *((source.path(part), result["files"][part]) for part in PARTS),
            ]
        )
    ):
        raise ValueError("Unrecognized language or acoustic sources")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    torch.set_num_threads(1)
    prepared = prepare(parser.parse_args().build)
    print(prepared["initial"]["shapes"], prepared["local"]["shapes"], ps.digest(INPUTS))

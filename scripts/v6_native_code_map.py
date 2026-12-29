import argparse
import json
from pathlib import Path

import numpy as np

from scripts import v6_gated_views as wf
from scripts import v6_native_code_data as source
from scripts import v6_reference_score as base
from scripts import v6_speaker_history as history
from scripts import v6_speaker_views as mv
from scripts.v6_prosem import committed, digest, write_json
from scripts.v6_prosem_audio import load, publish

READOUT = source.DESIGN.with_name("native_code_readout.json")
CODES = source.ROOT / "mapping.npz"
NAMES = source.PLAN["choice"]
LABELS = source.PLAN["labels"]
DECISIONS = source.PLAN["evidence"]["readers"]


def classify(z, closed=False):
    if (
        z.ndim != 3
        or z.shape[0] != 3
        or z.shape[1] == 0
        or z.shape[2] != len(NAMES)
        or z.dtype != np.float32
        or not np.isfinite(z).all()
    ):
        raise ValueError("Expected three finite calibrated eight-way logits")
    average = z.mean(0, dtype=np.float64)
    columns = np.array([LABELS.index(name) if name in LABELS else 0 for name in NAMES], np.int64)
    if closed:
        average[:, [i for i, name in enumerate(NAMES) if name not in LABELS]] = -np.inf
    return columns[average.argmax(1)]


def empty_logits(z, names, rows):
    if (
        z.shape != (3, len(names), 4, rows, 8)
        or names.count("empty") != 1
        or z.dtype != np.float32
        or not np.isfinite(z).all()
    ):
        raise ValueError("Mismatched listening arrays or control names")
    selected = z[:, names.index("empty")]
    if not np.all(selected[:, 0:1] == selected):
        raise ValueError("No-history predictions changed across orders")
    return selected[:, 0].copy()


def permutation(rows):
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows):
        raise ValueError("Expected one row per clip")
    order = np.arange(len(rows))
    for key in np.unique(rows):
        index = np.flatnonzero(rows == key)
        if len(index) < 2:
            raise ValueError("Missing same-script donor")
        order[index] = np.roll(index, -1)
    return order


def population(items):
    ids = [r["id"] for r in items]
    actors = [str(r["speaker"]) for r in items]
    if len(set(ids)) != len(items) or not items:
        raise ValueError("Duplicate held identifier")
    return {
        "n": len(items),
        "speakers": len(set(actors)),
        "ids": history.sha(ids),
        "order": history.sha(list(zip(ids, actors, strict=True))),
    }


def match(items, paths, receipt):
    expected = population(items)
    if not all(receipt.get(k) == v for k, v in expected.items()):
        raise ValueError("Listener order or actor mismatch")
    index = {row["path"]: i for i, row in enumerate(items)}
    if (
        len(index) != len(items)
        or not paths
        or len(set(paths)) != len(paths)
        or not set(paths) <= index.keys()
    ):
        raise ValueError("Missing or repeated audio path")
    return np.array([index[path] for path in paths], np.int64)


def roots():
    records = {
        "mv": (mv.pool.PRED, mv.path_for, mv.CFG["names"]),
        "wf": (wf.pool.PRED, wf.path_for, wf.CFG["names"]),
        "guided": (base.PRED, base.path_for, base.CONDITIONS),
    }
    return records


def reader_paths():
    for key in DECISIONS:
        family, arm = key.split("_", 1)
        yield key, family, key if family == "guided" else arm


def assignments():
    cfg = source.protocol()
    inputs = source.read(source.INPUTS)
    if (
        inputs["design"] != committed(source.DESIGN)
        or cfg["evidence"]["primary"] != "mv_wide"
        or len(set(DECISIONS)) != 8
    ):
        raise ValueError("Changed delivery experiment")
    stamp = source.corpus.read("inputs")
    table = source.corpus.META
    if digest(table) != stamp["folds"]:
        raise ValueError("Changed clip metadata")
    lookups = roots()
    records = {k: source.read(path) for k, (path, _, _) in lookups.items()}
    if records["wf"]["baseline"] != committed(mv.pool.PRED) or records["wf"]["fit"] != committed(
        wf.pool.FIT
    ):
        raise ValueError("Unmatched listener comparison")
    archive = load(source.path("test"), inputs["files"]["test"]["sha"])
    expected, rows = source.unique_prompts(source.source_language(stamp, "test"))
    if set(archive) != set(expected) or any(
        not np.array_equal(expected[k], archive[k]) for k in expected
    ):
        raise ValueError("Missing or changed prompt bank")
    transfers = [
        item
        for item in json.loads(table.read_bytes())
        if item["corpus"] == "cremad" and item["fold"] == -1
    ]
    panel = source.corpus.panels()["test"]
    if source.corpus.fingerprint(panel) != stamp["inputs"]["test"]["order"] or len(rows) != len(
        panel["clips"]
    ):
        raise ValueError("Clip order changed")
    names = [item["audio_path"] for item in panel["clips"]]
    result = {"rows": rows.astype(np.int64), "permuted": permutation(rows)}
    trajectory = records["mv"]["trajectory"]["cremad"]
    indices = match(transfers, names, trajectory)
    for key, family, arm in reader_paths():
        _, locate, controls = lookups[family]
        record = records[family]
        if record["trajectory"]["cremad"] != trajectory:
            raise ValueError("Unaligned listening populations")
        item = record["arrays"][arm]["cremad"]
        packet = load(locate(arm, "cremad"), item["sha"])
        if set(packet) != {"logits"} or list(packet["logits"].shape) != item["shape"]:
            raise ValueError("Invalid stored reading")
        tensor = empty_logits(packet["logits"], controls, trajectory["n"])
        result[key] = classify(tensor)[indices]
        result[key + "_closed"] = classify(tensor, True)[indices]
    return result


def freeze(build=False):
    if build and READOUT.exists():
        raise ValueError("Delivery alignment sealed")
    result = assignments()
    if build:
        publish(CODES, result)
    current = digest(CODES)
    actual = load(CODES, current)
    if set(result) != set(actual) or any(
        not np.array_equal(result[k], actual[k]) or actual[k].dtype != np.int64 for k in result
    ):
        raise ValueError("Different delivery assignments")
    stamp = {
        "design": committed(source.DESIGN),
        "script": committed(Path(__file__).relative_to(Path.cwd())),
        "inputs": committed(source.INPUTS),
        "banks": {k: committed(p) for k, (p, _, _) in roots().items()},
        "items": len(result["rows"]),
        "sha": current,
        "readers": DECISIONS,
    }
    if build:
        write_json(READOUT, stamp)
    elif source.read(READOUT) != stamp:
        raise ValueError("Mapping receipt changed")
    return stamp


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    receipt = freeze(args.freeze)
    print(receipt["items"], len(receipt["readers"]), receipt["sha"])

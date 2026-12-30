from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from scripts import v6_polyglot_pool as pool
from scripts import v6_polyglot_portable as portable
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed

PROVIDER = "polyglot_export_v1"
SOURCES = (
    Path("scripts/v6_polyglot_bank.py"),
    Path("scripts/run_v6_polyglot_export.py"),
    Path("scripts/v6_polyglot_export.py"),
    pool.SPEC.with_name("polyglot_export_plan.json"),
    *portable.SOURCES,
)
EXTRA = pool.NAMES[len(pool.SHARED) :]


def accepts(inputs):
    return (
        inputs.get("provider") == PROVIDER
        and portable.is_digest(inputs.get("export"))
        and set(inputs) == {"provider", "split", "pins", "export", "reference", "torch", "numpy"}
    )


def receipt(split):
    return pool.SPEC.with_name(f"polyglot_export_{split}.json")


def exported(split):
    from scripts.run_v6_polyglot_export import frozen

    return frozen(split)


def require_fit():
    features = committed(pool.INPUTS)["inputs"]
    reader = committed(pool.FIT)["metadata"]["reader"]
    if (
        not accepts(features)
        or features["split"] != pool.DEV
        or features["export"] != pin(receipt(pool.DEV))
        or any(reader.get(str(p)) != pin(p) for p in (*SOURCES, pool.INPUTS))
    ):
        raise ValueError("Commit the matching exported development fit first")


def shared(split, gated, prior):
    base, original = gated.existing.sources(split)
    if original != prior["original"]:
        raise ValueError("Changed anchor feature lineage")
    views = {k: base[k] for k in pool.SHARED[:2]}
    del base
    wf, provenance = gated.collect(split, "wf")
    if provenance != prior["parts"]["wf"]:
        raise ValueError("Changed WavLM evidence")
    views.update(wf)
    hashes = {k: gated.audio.src.array_hash(v) for k, v in views.items()}
    if set(views) != set(pool.SHARED) or any(
        len(v) != prior["rows"] or hashes[k] != prior["hashes"][k] for k, v in views.items()
    ):
        raise ValueError("Changed comparison features")
    return views, hashes


def aligned(folder, reference, part, seal, wf):
    lo = part["lo"]
    marker = portable.packet(folder, lo).with_suffix(".json")
    portable.audio.require_file(marker, part["local"])
    local = json.loads(marker.read_bytes())
    meta = local["inputs"]
    order = {k: meta[k] for k in ("rows", "ticks", "group", "offset")}
    path = reference / f"{lo:05d}.npz"
    sidecar = path.with_suffix(".json")
    if (
        local["sha"] != part["sha"]
        or meta["source"] != seal["inputs"]
        or meta["offset"] != lo
        or meta["group"] != part["group"]
        or len(meta["ticks"]) != part["hi"] - lo
        or sum(meta["ticks"]) != part["ticks"]
        or sidecar.is_symlink()
        or json.loads(sidecar.read_bytes())
        != {"inputs": wf["inputs"] | order, "sha": wf["parts"][path.name]}
    ):
        raise ValueError("Recording roster, order or tick mismatch")


def load_block(path, expected, rows):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected an ordinary exported packet")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Changed exported packet")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if len(z.files) != len(EXTRA) or set(z.files) != set(EXTRA):
            raise ValueError("Missing or unexpected exported views")
        data = dict(z)
    pool.validate(data, rows)
    return data


def assemble(split, seal, wf, reference, blocks):
    count = seal["rows"]
    if wf["rows"] != count or len(wf["parts"]) != len(seal["blocks"]):
        raise ValueError("Mismatched WavLM and export layouts")
    folder = portable.directory(split)
    views = {k: np.empty((count, pool.DEFAULT.width * 2), np.float32) for k in EXTRA}
    parts = {}
    seen = set()
    offset = 0
    for part, (lo, hi, path, sha) in zip(seal["blocks"], blocks, strict=True):
        if (
            type(lo) is not int
            or type(hi) is not int
            or not offset == lo < hi <= count
            or (lo, hi) != (part["lo"], part["hi"])
            or not isinstance(path, Path)
            or path.resolve() in seen
        ):
            raise ValueError("Missing, repeated or reordered export block")
        aligned(folder, reference, part, seal, wf)
        for key, values in load_block(path, sha, hi - lo).items():
            views[key][lo:hi] = values
        parts[f"{lo:05d}.npz"] = sha
        seen.add(path.resolve())
        offset = hi
    if offset != count:
        raise ValueError("Incomplete export")
    return views, parts


def combine(split):
    from scripts import v6_gated_pool as gated

    if split not in portable.SPLITS or pool.DEV != gated.DEV:
        raise ValueError("Unknown feature split")
    if split != pool.DEV:
        require_fit()
    if torch.get_num_threads() != 1 or torch.backends.mkldnn.enabled:
        raise ValueError("Expected single-thread native reader")
    _, pins = pool.inputs.guard()
    seal = portable.frozen(split)
    anchor = gated.INPUTS if split == pool.DEV else gated.PRED
    prior = committed(anchor) if split == pool.DEV else committed(anchor)["sources"][split]
    paths = (*SOURCES, portable.receipt(split), anchor, Path("scripts/v6_gated_pool.py"))
    stamp = {
        "provider": PROVIDER,
        "split": split,
        "pins": pins | {str(p): pin(p) for p in paths},
        "export": pin(receipt(split)),
        "reference": prior["parts"]["wf"]["inputs"],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    export = exported(split)
    if export["receipt"] != stamp["export"] or seal["rows"] != prior["rows"]:
        raise ValueError("Unmatched export or population")
    views, hashes = shared(split, gated, prior)
    extra, parts = assemble(
        split, seal, prior["parts"]["wf"], gated.ROOT / split / "wf", export["blocks"]
    )
    views.update(extra)
    hashes.update({k: gated.audio.src.array_hash(v) for k, v in extra.items()})
    if pin(receipt(split)) != stamp["export"] or any(
        pin(p) != stamp["pins"][str(p)] for p in paths
    ):
        raise ValueError("Feature provenance changed during replay")
    return views, {"inputs": stamp, "rows": seal["rows"], "parts": parts, "hashes": hashes}


def development():
    expected = committed(pool.INPUTS)
    if not accepts(expected["inputs"]) or expected["inputs"]["split"] != pool.DEV:
        raise ValueError("Different development provider")
    data, record = combine(pool.DEV)
    if record != expected:
        raise ValueError("Changed exported development features")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("seal", "verify"))
    args = parser.parse_args()
    pool.parity.native_cpu()
    if args.stage == "seal":
        if any(p.exists() for p in (pool.INPUTS, pool.FIT, pool.PRED)):
            raise ValueError("Closed development feature stage")
        _, record = combine(pool.DEV)
        portable.lock(pool.INPUTS, record)
        count = record["rows"]
    else:
        count = len(development()["small"])
    print(args.stage, count, digest(pool.INPUTS), flush=True)


if __name__ == "__main__":
    main()

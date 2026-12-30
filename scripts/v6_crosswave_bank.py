from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from scripts import run_v6_crosswave_windows as export
from scripts import v6_crosswave_pool as pool
from scripts import v6_crosswave_portable as portable
from scripts.v6_cache import digest
from scripts.v6_polyglot_portable_source import array_hash as hash_array
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

ROOT = portable.ROOT.parent / "listener"
SPEC = portable.inputs.PLAN
FEATURES = SPEC.with_name("crosswave_features.json")
DEV = portable.audio.DEV
SHARED = ("small", "wide_delta")
NAMES = SHARED + pool.KEYS
SOURCES = tuple(
    Path("scripts", name + ".py")
    for name in (
        "v6_crosswave_bank",
        "v6_crosswave_portable",
        "v6_crosswave_apple",
        "v6_crosswave_pool",
        "v6_polyglot_bank",
        "v6_polyglot_portable",
        "v6_polyglot_portable_source",
        "v6_gated_pool",
        "v6_context_pool",
        "run_v6_crosswave_export",
        "run_v6_crosswave_aligned",
        "run_v6_crosswave_windows",
        "v6_crosswave_aligned",
        "v6_crosswave_sweep",
    )
)


def anchors(split, ctx, prior):
    cfg = ctx.protocol()
    meta = ctx.pinned(split)
    if meta != prior["original"]["inputs"]:
        raise ValueError("Different shared features")
    previous = ctx.previous
    joined = previous.vectors("wide_delta", split, False)
    views = {
        "small": ctx.bank.src.read(cfg["anchor"], split, meta["anchored"]),
        "wide_delta": previous.bank.subspace(joined, cfg["subspace"]),
    }
    if any(
        x.shape != (prior["rows"], ctx.PLAN["widths"][key])
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or hash_array(x) != prior["hashes"][key]
        for key, x in views.items()
    ):
        raise ValueError("Expected exact existing small and wide views")
    return views


def verify_blocks(directory, reference, seal, wf, blocks):
    from scripts.v6_polyglot_bank import aligned

    hashes = {key: hashlib.sha256() for key in pool.KEYS}
    if seal["rows"] != wf["rows"] or len(wf["parts"]) != len(seal["blocks"]):
        raise ValueError("Expected the same listener recordings and blocks")
    parts = {}
    paths = set()
    end = 0
    for part, (lo, hi, path, sha) in zip(seal["blocks"], blocks, strict=True):
        if (
            type(lo) is not int
            or type(hi) is not int
            or not end == lo < hi <= seal["rows"]
            or (lo, hi) != (part["lo"], part["hi"])
            or not isinstance(path, Path)
            or path.resolve() != path.absolute()
            or path in paths
        ):
            raise ValueError("Invalid exported block or file order")
        aligned(directory, reference, part, seal, wf)
        portable.audio.require_file(path, sha)
        with np.load(path, allow_pickle=False) as z:
            if len(z.files) != len(pool.KEYS):
                raise ValueError("Unexpected pool column count")
            values = dict(z)
        pool.validate(values, hi - lo)
        for k, x in values.items():
            hashes[k].update(memoryview(np.ascontiguousarray(x)).cast("B"))
        parts[f"{lo:05d}.npz"] = sha
        end = hi
        paths.add(path)
    if not end or end != seal["rows"]:
        raise ValueError("Incomplete pooled recording set")
    return {"parts": parts, "hashes": {k: h.hexdigest() for k, h in hashes.items()}}


def column(blocks, key, count, expected):
    if key not in pool.KEYS:
        raise ValueError("Unknown speech layer")
    x = np.empty((count, 2560), np.float32)
    end = 0
    for lo, hi, path, sha in blocks:
        if not end == lo < hi <= count:
            raise ValueError("Missing or overlapping features")
        portable.audio.require_file(path, sha)
        with np.load(path, allow_pickle=False) as z:
            y = z[key]
        if y.shape != (hi - lo, x.shape[1]) or y.dtype != x.dtype:
            raise ValueError("Wrong speech width or storage type")
        x[lo:hi] = y
        end = hi
    if end != count or hash_array(x) != expected:
        raise ValueError("Wrong data for this layer")
    return x


def features(split):
    import torch

    from scripts import v6_gated_pool as gated

    if (
        split not in portable.disk.SPLITS
        or export.KEYS != pool.KEYS
        or gated.DEV != DEV
    ):
        raise ValueError("Unknown recording panel or features")
    if torch.backends.mkldnn.enabled or torch.get_num_threads() != 1:
        raise ValueError("Require native CPU single thread")
    contract = committed(SPEC)
    anchor = gated.INPUTS if split == DEV else gated.PRED
    prior = committed(anchor)
    if split != DEV:
        if pin(anchor) != contract["pins"][anchor.name]:
            raise ValueError("Changed prior panel order")
        prior = prior["sources"][split]
    paths = (SPEC, *SOURCES, anchor, portable.receipt(split), export.receipt(split))
    stamp = {
        "split": split,
        "pins": {str(p): pin(p) for p in paths},
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }
    seal = portable.frozen(split)
    result = export.frozen(split)
    if (
        result["receipt"] != stamp["pins"][str(export.receipt(split))]
        or seal["rows"] != prior["rows"]
    ):
        raise ValueError("Wrong population or export")
    blocks = result["blocks"]
    check = verify_blocks(
        portable.folder(split),
        gated.ROOT / split / "wf",
        seal,
        prior["parts"]["wf"],
        blocks,
    )
    first = anchors(split, gated.existing, prior)
    check["hashes"].update({k: prior["hashes"][k] for k in SHARED})
    if any(pin(p) != stamp["pins"][str(p)] for p in paths):
        raise ValueError("Feature lineage changed")
    return first, blocks, {"inputs": stamp, "rows": seal["rows"], **check}


def verified(split):
    first, blocks, source = features(split)
    if split == DEV and committed(FEATURES) != source:
        raise ValueError("Unsealed development features")

    def rows():
        for key in SHARED:
            yield key, first.pop(key)
        for key in pool.KEYS:
            yield key, column(blocks, key, source["rows"], source["hashes"][key])

    return source, rows()


def main():
    from scripts.v6_polyglot_parity import native_cpu

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("seal", "verify"))
    args = parser.parse_args()
    native_cpu()
    if args.stage == "seal":
        if portable.FIT.exists() or portable.PRED.exists():
            raise ValueError("Already selected")
        source = features(DEV)[2]
        write_once(FEATURES, source)
    else:
        source, rows = verified(DEV)
        for key, data in rows:
            if hash_array(data) != source["hashes"][key]:
                raise ValueError("Changed speech feature")
            del data
    print(
        args.stage, source["rows"], len(source["parts"]), digest(FEATURES), flush=True
    )


if __name__ == "__main__":
    main()

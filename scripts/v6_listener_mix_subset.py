from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from contextlib import ExitStack
from itertools import compress
from pathlib import Path

import numpy as np

from scripts import v6_listener_mix_overlap as overlap
from scripts import v6_listener_mix_transfer as original
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = original.INPUTS.with_name("listener_mix_subset_plan.json")
PLAN_HASH = "f27bb5cf728d31242c25a53895e474226654b49361b765790252be7e0ee56b9c"
DESIGN = json.loads(PLAN.read_bytes())
SPEC = original.SPEC
LANGUAGES = original.LANGUAGES
Recording = original.Recording
ROOT = original.ROOT / "singleton"
MASK = ROOT / "keep.npz"
INPUTS = PLAN.with_name("listener_mix_subset_inputs.json")
PREDICTIONS = PLAN.with_name("listener_mix_subset_predictions.json")
AUDIT = PLAN.with_name("listener_mix_subset_ratings.json")
RESULT = PLAN.with_name("listener_mix_subset_test.json")


def protocol(record):
    if (
        record != DESIGN
        or digest(PLAN) != PLAN_HASH
        or digest(overlap.LOCK) != record["previous_stop"]
        or digest(original.dev.PLAN) != record["protocol"]
    ):
        raise ValueError("Changed exploratory protocol")


def require_seals():
    protocol(committed(PLAN))
    refusal = committed(overlap.LOCK)
    if (
        not refusal["refused"]
        or refusal["primary_eligible"]
        or refusal["code"] != original.dependencies()
        or refusal["audit"] != digest(Path(overlap.__file__))
        or refusal["index"] != digest(original.INDEX)
        or any(
            f.exists()
            for f in (original.INPUTS, original.PREDICTIONS, original.AUDIT, original.RESULT)
        )
    ):
        raise ValueError("Original transfer must remain closed")
    original.require_seals()
    return refusal


def dependencies():
    files = (PLAN, overlap.LOCK, Path(overlap.__file__), Path(__file__))
    return original.dependencies() | {str(f): digest(f) for f in files}


def select(rows, known, albanian, minimum_persian):
    counts = Counter(key for _, key, _ in rows)
    if set(counts) & known or any(lang not in LANGUAGES for lang, _, _ in rows):
        raise ValueError("Invalid evaluation source or prior overlap")
    keep = np.array([counts[key] == 1 for _, key, _ in rows], dtype=bool)
    retained = Counter(lang for lang, _, _ in compress(rows, keep))
    if (
        sum(lang == "albemo" for lang, _, _ in rows) != albanian
        or retained["albemo"] != albanian
        or retained["shemo"] < minimum_persian
    ):
        raise ValueError("Too few unique recordings")
    return keep


def select_bank(data, keep):
    frames, ticks = data["frames"], data["ticks"]
    original.dev.check_layout(frames, ticks)
    if keep.dtype != np.bool_ or keep.shape != ticks.shape or not keep.any():
        raise ValueError("Invalid selection")
    if keep.all():
        return data
    selected = {"ticks": ticks[keep], "frames": frames[np.repeat(keep, ticks.astype(np.int64) * 4)]}
    original.dev.check_layout(selected["frames"], selected["ticks"])
    return selected


def raw_block(archives, refusal, language, file, rows, allow_extract):
    path = original.ROOT / file
    stamp = {k: refusal[k] for k in ("code", "archives", "index")} | {"file": file}
    if not cached(path, stamp):
        if not allow_extract or path.exists() or path.with_suffix(".json").exists():
            raise ValueError("Source cache changed")
        series = [original.features(a, archives[a].read(n)) for a, n in rows]
        ticks = np.array([len(x) // 4 for x in series], dtype=np.int32)
        save(path, stamp, {"frames": np.concatenate(series), "ticks": ticks})
    with np.load(path, allow_pickle=False) as payload:
        total = int(payload["ticks"].sum())
    return {"language": language, "file": file, "n": len(rows), "ticks": total, "sha": digest(path)}


def selection(allow_extract):
    refusal = require_seals()
    code = dependencies()
    for a in original.ORDER:
        if original.archive_sha(a, original.archive_path(a)) != refusal["archives"][a]:
            raise ValueError("Changed transfer archive")
    known = original.training_keys()
    rows = []
    source = []
    with ExitStack() as stack:
        archives = {
            a: stack.enter_context(zipfile.ZipFile(original.archive_path(a)))
            for a in original.ORDER
        }
        index = {a: original.clips(z, a) for a, z in archives.items()}
        if json.loads(original.INDEX.read_bytes()) != index:
            raise ValueError("New source order")
        for lang, file, entries in original.slices(index):
            b = raw_block(archives, refusal, lang, file, entries, allow_extract)
            source.append(b)
            rows.extend(overlap.features(lang, original.bank(b)))
    if source[: len(refusal["blocks"])] != refusal["blocks"]:
        raise ValueError("Failed blocks changed")
    selected = select(rows, known, SPEC["albemo"]["rows"], DESIGN["minimum_shemo"])
    counts = Counter(lang for lang, _, _ in compress(rows, selected))
    mask = {}
    offset = 0
    for b in source:
        stop = offset + b["n"]
        key = b["file"]
        mask[key] = selected[offset:stop]
        if not mask[key].any():
            raise ValueError("Lost a complete evaluation block")
        offset = stop
    if offset != len(rows) or code != dependencies():
        raise ValueError("Source changed during selection")
    stamp = {"code": code, "blocks": source}
    if allow_extract and not MASK.exists():
        save(MASK, stamp, mask)
    if not cached(MASK, stamp):
        raise ValueError("Changed selection cache")
    with np.load(MASK, allow_pickle=False) as z:
        if set(z.files) != set(mask) or any(not np.array_equal(mask[k], z[k]) for k in mask):
            raise ValueError("Unverified selection")
    return stamp | {
        "mask_sha": digest(MASK),
        "rows": dict(counts),
        "census": overlap.report(rows, known),
        "status": DESIGN["status"],
        "primary_passed": False,
    }


def manifest():
    require_seals()
    record = committed(INPUTS)
    if (
        record["code"] != dependencies()
        or record["mask_sha"] != digest(MASK)
        or record["primary_passed"] is not False
    ):
        raise ValueError("Changed evaluation manifest")
    index = json.loads(original.INDEX.read_bytes())
    blocks = []
    totals = Counter()
    with np.load(MASK, allow_pickle=False) as z:
        for raw, (language, file, rows) in zip(
            record["blocks"], original.slices(index), strict=True
        ):
            mask = z[file]
            if (
                raw["language"] != language
                or raw["file"] != file
                or raw["n"] != len(rows)
                or mask.shape != (len(rows),)
                or mask.dtype != np.bool_
                or not mask.any()
                or digest(original.ROOT / file) != raw["sha"]
            ):
                raise ValueError("Changed transfer block")
            n = int(mask.sum())
            totals[language] += n
            blocks.append(raw | {"raw": raw, "keep": mask, "n": n})
    if dict(totals) != record["rows"]:
        raise ValueError("Unmatched evaluation counts")
    return blocks


def bank(block):
    return select_bank(original.bank(block["raw"]), block["keep"])


def indices(language):
    if language not in LANGUAGES:
        raise ValueError("Unknown language")
    committed(PREDICTIONS)
    blocks = manifest()
    index = json.loads(original.INDEX.read_bytes())
    return [
        original.parse(a, n)
        for block, (lang, _, rows) in zip(blocks, original.slices(index), strict=True)
        if lang == language
        for a, n in compress(rows, block["keep"])
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("extract", "verify"))
    args = cli.parse_args()
    if args.action == "extract":
        if any(p.exists() for p in (INPUTS, PREDICTIONS, AUDIT, RESULT)):
            raise ValueError("Closed selection")
        result = selection(True)
        write_once(INPUTS, result)
    else:
        result = selection(False)
        if result != committed(INPUTS):
            raise ValueError("Changed selection")
        for item in manifest():
            bank(item)
    print(result["rows"], result["census"])

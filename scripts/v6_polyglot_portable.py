from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import tempfile
from pathlib import Path
from time import monotonic

if __name__ == "__main__":
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"

import numpy as np

from adaptive_s2s import polyglot_mel as mel
from scripts import v6_polyglot_inputs as original
from scripts import v6_polyglot_portable_source as audio
from scripts import v6_polyglot_source as source
from scripts.v6_cache import digest, save
from scripts.v6_italian_data import key as row_key
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

DEV = audio.DEV
SPLITS = (DEV, *audio.DOMAINS)
ROOT = original.ROOT / "portable"
PLAN = original.PLAN.with_name("polyglot_portable_plan.json")
FIT = original.PLAN.with_name("polyglot_fit.json")
PRED = original.PLAN.with_name("polyglot_predictions.json")
SOURCES = (Path("scripts/v6_polyglot_portable.py"), Path("scripts/v6_polyglot_portable_source.py"))
_BUILT = set()


def receipt(split):
    if split not in SPLITS:
        raise ValueError("Unknown speech split")
    return PLAN.with_name(f"polyglot_portable_{split}.json")


def layout(ordering, split):
    offset = 0
    for group, size in enumerate(ordering["groups"][split]):
        for start in range(0, size, ordering["step"]):
            end = min(start + ordering["step"], size)
            yield group, start, offset + start, offset + end
        offset += size


def protocol():
    plan = committed(PLAN)
    if plan["study"] != "polyglot_stream_portable_inputs" or plan["version"] != 1:
        raise ValueError("Unexpected preparation plan")
    for path, expected in plan["pins"].items():
        audio.require_file(Path(path), expected)
    proof = audio.manifest(original.INPUTS.name)
    parent = audio.manifest(source.INPUTS.name)
    chunk = audio.manifest("chunk_inputs.json")
    prior = audio.manifest("wf_readout_inputs.json")
    limits = audio.manifest("wf_readout_plan.json")["generated_speaker_features"]["limits"]
    groups = plan["ordering"]
    train = plan["reuse"]
    if (
        proof["pins"] != {str(f): plan["pins"][str(f)] for f in original.FILES}
        or not proof["split"] == parent["split"] == chunk["split"]
        or not train["rows"] == proof["rows"] == parent["n"] == chunk["n"]
        or train["ticks"] != proof["ticks"]
        or not train["ticks"] * 4 == parent["frames"] == chunk["frames"]
        or train["shards"] != len(proof["files"])
        or groups["step"] != limits["samples"]
        or plan["feature"]["worker_frame_limit"] != limits["frames_per_batch"]
        or any(len(list(layout(groups, d))) != groups["blocks"][d] for d in SPLITS)
        or prior["rows"] != sum(groups["groups"][DEV])
        or set(prior["parts"]["wf"]["parts"])
        != {f"{lo:05d}.npz" for _, _, lo, _ in layout(groups, DEV)}
    ):
        raise ValueError("Incompatible source lineage or panel geometry")
    return plan, {"plan": pin(PLAN), "sources": {str(p): pin(p) for p in SOURCES}}


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def validate_fit(fit, arms, seeds, powers):
    models = fit["models"]
    if set(models) != set(arms) or len(arms) != 6:
        raise ValueError("Missing fitted arm")
    for record in models.values():
        cases = record["cases"]
        chosen = record["selected"]
        if (
            len(cases) != len(powers)
            or any([r["seed"] for r in group] != seeds for group in cases)
            or any(
                not is_digest(r["file"])
                or type(r["score"]) not in (int, float)
                or not math.isfinite(r["score"])
                or r["score"] <= 0
                for group in cases for r in group
            )
            or type(chosen) is not int
            or chosen != int(np.argmin(np.array([[r["score"] for r in g] for g in cases]).mean(1)))
        ):
            raise ValueError("Incomplete or inconsistent development fit")


def design(split, build=False):
    path = receipt(split)
    if build and (path.exists() or (FIT if split == DEV else PRED).exists()):
        raise ValueError("Closed preparation stage")
    plan, stamp = protocol()
    if split != DEV:
        dev = receipt(DEV)
        if not dev.is_file() or not FIT.is_file():
            raise ValueError("Commit the development input and fit seals before held access")
        check_seal(committed(dev), stamp | {"split": DEV}, plan)
        validate_fit(
            committed(FIT),
            audio.manifest(original.PLAN.name)["readout"]["arms"],
            audio.manifest("listener_reference_plan.json")["training"]["seeds"],
            audio.manifest("wf_readout_plan.json")["selection"]["exponents"],
        )
        stamp |= {"development": pin(dev), "fit": pin(FIT)}
    return plan, stamp | {"split": split}


def directory(split):
    path = ROOT / split
    if ROOT.is_symlink() or path.is_symlink():
        raise ValueError("Unexpected portable directory link")
    return path


def prefix(folder, blocks):
    if not folder.exists():
        return 0
    names = {entry.name for entry in folder.iterdir()}
    if names != {f"{lo:05d}" for _, _, lo, _ in blocks[: len(names)]}:
        raise ValueError("Foreign or noncontiguous portable blocks")
    return len(names)


def packet(folder, lo):
    return folder / f"{lo:05d}" / f"{lo:05d}.npz"


def inspect(path):
    marker = path.with_suffix(".json")
    if (
        path.parent.is_symlink()
        or not path.parent.is_dir()
        or {f.name for f in path.parent.iterdir()} != {path.name, marker.name}
        or any(p.is_symlink() or not p.is_file() for p in (path, marker))
    ):
        raise ValueError("Incomplete or foreign block contents")
    return digest(path), digest(marker)


def prepare(group, start, counts, frontend, replay):
    output = np.empty((int(counts.sum()) * mel.PER_TICK, mel.MELS), np.float16)
    pcm = []
    pos = 0
    for j, n in enumerate(counts):
        i = start + j
        wave, full = group.read(i)
        if (
            wave.shape != (int(n) * mel.TICK,)
            or wave.dtype != np.float32
            or not np.max(np.abs(wave)) <= 1.1
            or not is_digest(full)
        ):
            raise ValueError("Unverified waveform")
        pcm.append([full, audio.array_hash(wave)])
        end = pos + int(n) * mel.PER_TICK
        if not replay and group.cache is not None and i in group.ranks:
            output[pos:end] = group.cache[group.ranks[i]]
        else:
            pack = mel.pack if replay or n > 64 else source.stream_pack
            output[pos:end] = pack(frontend, [wave], counts[j : j + 1])["mel"]
        pos = end
    return {"ticks": counts.copy(), "mel": output}, pcm


def publish(path, meta, data):
    with tempfile.TemporaryDirectory(dir=path.parent.parent.parent, prefix=".portable-") as tmp:
        pending = Path(tmp) / path.parent.name / path.name
        save(pending, meta, data)
        if path.parent.exists() or path.parent.is_symlink():
            raise ValueError("Refusing to overwrite a block")
        pending.parent.rename(path.parent)


def packed_sha(data):
    with io.BytesIO() as stream:
        np.savez(stream, **data)
        return hashlib.sha256(stream.getbuffer()).hexdigest()


def block(folder, bounds, group, frontend, stamp, reuse, replay):
    index, start, lo, hi = bounds
    path = packet(folder, lo)
    end = start + hi - lo
    ticks = group.ticks[start:end]
    meta = {
        "source": stamp,
        "group": index,
        "offset": lo,
        "rows": row_key(group.names[start:end]),
        "ticks": ticks.tolist(),
        "reuse": reuse,
    }
    expected = None
    if replay or not path.parent.exists():
        data, pcm = prepare(group, start, ticks, frontend, replay)
        meta["pcm"] = pcm
        if replay:
            expected = packed_sha(data)
        else:
            publish(path, meta, data)
        del data
    sha, local = inspect(path)
    marker = json.loads(path.with_suffix(".json").read_bytes())
    if "pcm" not in meta:
        pairs = marker["inputs"]["pcm"]
        if len(pairs) != hi - lo or any(
            not isinstance(pair, list) or len(pair) != 2 or not all(map(is_digest, pair))
            for pair in pairs
        ):
            raise ValueError("Incomplete local provenance")
        meta["pcm"] = pairs
    if marker != {"inputs": meta, "sha": sha} or (expected is not None and sha != expected):
        raise ValueError("Block provenance, packet digest or PCM replay changed")
    with np.load(path, allow_pickle=False) as z:
        if z.files != ["ticks", "mel"]:
            raise ValueError("Unexpected portable member")
        mel.unpack(z, ticks)
    return {
        "group": index,
        "lo": lo,
        "hi": hi,
        "ticks": int(ticks.sum()),
        "sha": sha,
        "local": local,
    }


def check_seal(seal, stamp, plan):
    split = stamp["split"]
    parts = seal["blocks"]
    expected = list(layout(plan["ordering"], split))
    allowed = {0, plan["reuse"]["rows"]} if split == DEV else {0}
    if (
        seal["inputs"] != stamp
        or seal["rows"] != expected[-1][-1]
        or type(seal["reused"]) is not int
        or seal["reused"] not in allowed
        or len(parts) != len(expected)
        or seal["ticks"] != sum(p["ticks"] for p in parts)
    ):
        raise ValueError("Incomplete input seal")
    for p, (index, _, lo, hi) in zip(parts, expected, strict=True):
        if (
            (p["group"], p["lo"], p["hi"]) != (index, lo, hi)
            or type(p["ticks"]) is not int
            or not hi - lo <= p["ticks"] <= (hi - lo) * (plan["feature"]["worker_frame_limit"] // 4)
            or not is_digest(p["sha"])
            or not is_digest(p["local"])
        ):
            raise ValueError("Altered block geometry or digest")


def audit(folder, parts):
    for p in parts:
        if inspect(packet(folder, p["lo"])) != (p["sha"], p["local"]):
            raise ValueError("Portable packet or offline marker changed")


def lock(path, seal):
    if path.is_symlink():
        raise ValueError("Expected a local input seal")
    if path.exists():
        write_once(path, seal)
        return
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".portable-") as tmp:
        pending = Path(tmp) / path.name
        write_once(pending, seal)
        os.link(pending, path)


def process(split, seconds, replay):
    started = monotonic()
    if seconds is not None and (
        type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
    ):
        raise ValueError("Expected a positive time budget")
    if replay and split in _BUILT:
        raise ValueError("Run verification in a fresh process")
    plan, stamp = design(split, build=not replay)
    folder = directory(split)
    blocks = list(layout(plan["ordering"], split))
    ready = prefix(folder, blocks)
    if replay:
        if ready != len(blocks):
            raise ValueError("Finish every block before replay")
        first = packet(folder, 0)
        inspect(first)
        reuse = json.loads(first.with_suffix(".json").read_bytes())["inputs"]["reuse"]
        if type(reuse) is not bool or (split != DEV and reuse):
            raise ValueError("Invalid mel reuse declaration")
    else:
        _BUILT.add(split)
        reuse = split == DEV and audio.reuse_available(audio.manifest(original.INPUTS.name))
        folder.mkdir(parents=True, exist_ok=True)
    cfg = audio.manifest(original.PLAN.name)["backbone"]["files"][original.MEL]
    frontend = original.frontend(original.BASE / original.MEL, cfg)
    parts = []
    with audio.recordings(split, plan, reuse and not replay) as groups:
        for i, bounds in enumerate(blocks):
            if seconds is not None and monotonic() - started >= seconds:
                print("Paused", split, i, len(blocks), flush=True)
                return False
            part = block(folder, bounds, groups[bounds[0]], frontend, stamp, reuse, replay)
            parts.append(part)
            if replay or i >= ready:
                print("Replayed" if replay else "Built", split, part["hi"], flush=True)
        reused = sum(len(g.ranks) for g in groups) if reuse else 0
    seal = {
        "inputs": stamp,
        "rows": parts[-1]["hi"],
        "ticks": sum(p["ticks"] for p in parts),
        "reused": reused,
        "blocks": parts,
    }
    check_seal(seal, stamp, plan)
    if prefix(folder, blocks) != len(parts) or design(split, build=not replay)[1] != stamp:
        raise ValueError("Lineage changed during preparation")
    if replay:
        audit(folder, parts)
        lock(receipt(split), seal)
        print("Verified", split, seal["rows"], reused, digest(receipt(split)), flush=True)
    else:
        print("Awaiting independent replay", split, seal["rows"], reused, flush=True)
    return True


def build(split, seconds):
    return process(split, seconds, False)


def verify(split, seconds=None):
    return process(split, seconds, True)


def frozen(split):
    plan, stamp = design(split)
    seal = committed(receipt(split))
    check_seal(seal, stamp, plan)
    folder = directory(split)
    blocks = list(layout(plan["ordering"], split))
    if prefix(folder, blocks) != len(blocks):
        raise ValueError("Missing sealed blocks")
    audit(folder, seal["blocks"])
    return seal


def segments(split):
    seal = frozen(split)
    folder = directory(split)
    for part in seal["blocks"]:
        yield part["lo"], part["hi"], packet(folder, part["lo"]), part["sha"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("Expected a positive time budget")
    if args.verify:
        verify(args.split, args.seconds)
    else:
        build(args.split, args.seconds or 600)


if __name__ == "__main__":
    main()

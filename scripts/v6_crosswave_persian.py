from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
from itertools import compress
from pathlib import Path, PurePosixPath
from time import monotonic

if __name__ == "__main__":
    for key in (
        "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
    ):
        os.environ[key] = "1"

import numpy as np
import torch

from scripts import v6_crosswave_persian_audio as audio
from scripts import v6_crosswave_reader as reader
from scripts import v6_gated_views as base
from scripts import v6_persian_score as prior
from scripts.v6_cache import digest, save
from scripts.v6_polyglot_parity import native_cpu
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

bank = reader.bank
portable = bank.portable
listen = prior.listen
data = listen.data
PLAN = bank.SPEC.with_name("crosswave_persian_plan.json")
PLAN_SHA = "1ea130809f512e98fb117133da0812fb75bdac29bf973a8ee4a7a0943cb0083e"
FEATURES = PLAN.with_name("crosswave_persian_features.json")
PRED = PLAN.with_name("crosswave_persian_predictions.json")
RESULT = PLAN.with_name("crosswave_persian_test.json")
ROOT = portable.ROOT.parent / "persian"
CHECKPOINT = portable.ROOT.parent / "official"
BUILT = set()
VIEWS = (*bank.SHARED, *audio.KEYS)
BASELINES = ("gated", "late")
SOURCES = (
    "v6_crosswave_persian", "v6_crosswave_persian_audio", "v6_crosswave_export",
    "v6_crosswave_features", "v6_persian", "v6_persian_pool", "v6_persian_listen",
    "v6_persian_score", "v6_cache", "v6_speaker_stream",
)


def runtime():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("Use a single-thread Apple Silicon process")
    native_cpu()
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)


def contract():
    if pin(PLAN) != PLAN_SHA:
        raise ValueError("Changed Persian P65 registration")
    cfg = committed(PLAN)
    for name, expected in cfg["pins"].items():
        if name != data.RESULT.name and pin(PLAN.with_name(name)) != expected:
            raise ValueError("Different Persian or P65 lineage")
    if (
        tuple(cfg["reader"]["views"]) != VIEWS
        or tuple(reader.CONFIG["views"] + reader.ARMS["cross"]) != VIEWS
        or tuple(cfg["reader"]["controls"]) != reader.NAMES
        or listen.legacy.CONTROLS != reader.NAMES
        or cfg["encoder"]["shard_ticks"] != audio.SHARD_TICKS
        or cfg["encoder"]["taps_zero_based"] != [audio.pool.TAPS[i] - 1 for i in audio.INDICES]
        or cfg["sources"]["remote"]
        or data.protocol()["encoding"]["remote"]
    ):
        raise ValueError("Different frozen views, controls or scope")
    fit = reader.verify_fit()
    meta = fit["metadata"]
    if meta != reader.signature(base) | {"projection": meta["projection"]} or any(
        digest(base.pool.ROOT / "pca" / f"{key}.npz") != meta["projection"][key]
        for key in bank.SHARED
    ):
        raise ValueError("Changed primary fit")
    plan, proof = portable.prerequisites()
    portable.validate(committed(portable.receipt(bank.DEV)), proof | {"split": bank.DEV}, plan)
    dev = committed(bank.FEATURES)
    if dev["rows"] != 12674 or any(
        pin(Path(k)) != v for k, v in dev["inputs"]["pins"].items()
    ):
        raise ValueError("Changed development release")
    stamp = {
        "plan": PLAN_SHA, "fit": pin(reader.FIT), "adapter": proof["adapter"],
        "development": pin(bank.FEATURES), "manifest": digest(data.MANIFEST),
        "code": {k: pin(Path("scripts") / f"{k}.py") for k in SOURCES},
        "torch": str(torch.__version__), "numpy": np.__version__,
    }
    return cfg, fit, stamp


def source():
    manifest = committed(data.MANIFEST)
    old = data.subset.INPUTS
    if pin(old) != manifest["inputs"]["files"][str(old)]:
        raise ValueError("Changed duplicate exclusions")
    sources = [x for x in committed(old)["blocks"] if x["language"] == "shemo"]
    parts = [
        (row, range(meta["n"]))
        for row, meta in zip(sources, manifest["blocks"], strict=True)
    ]
    if len(parts) != 50 or sum(len(rows) for _, rows in parts) != data.N:
        raise ValueError("Wrong Persian panel")
    return manifest, parts


def signals(manifest, parts, j):
    waves, ticks, rates, sha = data.block(parts, manifest["inputs"], j)
    listen.features.require_source(manifest["blocks"][j], waves, ticks, sha)
    return waves, ticks, rates


def histories(ids, locked):
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != locked["order"]:
        raise ValueError("Changed retained clip order")
    _, actors = np.unique([key[:3] for key in ids], return_inverse=True)
    part = data.timeline(actors.astype(np.int32))
    if {k: data.fingerprint(v) for k, v in part.items()} != locked["schedule"]:
        raise ValueError("Changed Persian actor or order schedule")
    return part


def schedule(manifest):
    index = json.loads(data.original.INDEX.read_bytes())
    ids = [
        PurePosixPath(name).stem
        for block, (lang, _, rows) in zip(
            data.subset.manifest(), data.original.slices(index), strict=True
        )
        if lang == "shemo"
        for _, name in compress(rows, block["keep"])
    ]
    return histories(ids, manifest["inputs"])


def archive(folder, stamp, values=None, expected=None):
    path = folder / "data.npz"
    if (
        folder.absolute() != folder.resolve() or path.is_symlink()
        or path.with_suffix(".json").is_symlink()
    ):
        raise ValueError("Expected a local result")
    if values is not None and expected is None and not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            staging = Path(tmp) / "completed"
            save(staging / path.name, stamp, values)
            staging.rename(folder)
    result = base.pool.audio.block(path, stamp, False)
    sha = digest(path)
    if (expected is not None and expected != sha) or (
        values is not None and audio.pool.fingerprint(result) != audio.pool.fingerprint(values)
    ):
        raise ValueError("Changed Persian archive or replay")
    return result, sha


def shard(stamp, row, values=None):
    meta = {k: row[k] for k in ("block", "lo", "hi", "ticks")}
    folder = ROOT / "shards" / f"{row['lo']:04d}"
    arrays, sha = archive(folder, stamp | meta, values, row.get("sha"))
    audio.pool._structure(arrays, (*audio.KEYS, "trace"))
    audio.pool._array(arrays["trace"], np.uint8, (64,))
    for key in audio.KEYS:
        audio.pool._array(arrays[key], np.float32, (row["hi"] - row["lo"], 2560))
    return arrays, sha


def witnesses(ticks, rates):
    if len(ticks) != len(rates):
        raise ValueError("Mismatched clip lengths and sampling rates")
    chosen = {int(np.argmax(ticks))}
    for rate in (22050, 44100):
        positions = np.flatnonzero(rates == rate)
        if not len(positions):
            raise ValueError("Missing original sample rate")
        chosen.update((int(positions[0]), int(positions[-1])))
    return sorted(chosen)


def extract(stamp, manifest, parts, directory, deadline, seal):
    if any(path.exists() for path in (FEATURES, PRED, RESULT)):
        raise ValueError("Already frozen")
    if seal and ROOT in BUILT:
        raise ValueError("Replay in a fresh process")
    available = sorted(p.name for p in (ROOT / "shards").glob("[0-9]*"))
    adapter = portable.train.ROOT / committed(portable.train.FIT)["training"]["job"] / "adapter.pt"
    records, lengths, rates = [], [], []
    offset = 0
    models = None
    for j in range(len(parts)):
        audio.budget(deadline)
        waves, ticks, sr = signals(manifest, parts, j)
        rates.append(sr)
        lengths.append(ticks)
        for a, b in audio.spans(ticks):
            row = {"block": j, "lo": offset + a, "hi": offset + b, "ticks": int(ticks[a:b].sum())}
            values = None
            if len(records) < len(available):
                if available[len(records)] != f"{row['lo']:04d}":
                    raise ValueError("Noncontiguous shard prefix")
            elif not seal:
                BUILT.add(ROOT)
                audio.budget(deadline)
                if models is None:
                    models = audio.load(directory, adapter, stamp["adapter"])
                values, _ = audio.encode(models, waves[a:b], ticks[a:b], deadline)
            _, sha = shard(stamp, row, values)
            records.append(row | {"sha": sha})
            if values is not None:
                print("saved", row["hi"], data.N, flush=True)
        offset += len(ticks)
    if len(available) > len(records):
        raise ValueError("Unexpected extra shards")
    if not seal:
        print("ready", len(records), offset, flush=True)
        return
    ticks, sr = np.concatenate(lengths), np.concatenate(rates)
    if (
        offset != data.N or int(ticks.sum()) != manifest["ticks"]
        or {str(k): int((sr == k).sum()) for k in np.unique(sr)} != manifest["rates"]
        or len({row["sha"] for row in records}) != len(records)
    ):
        raise ValueError("Changed Persian population")
    selected = witnesses(ticks, sr)
    starts = np.cumsum([0, *(len(x) for x in lengths)])
    audio.budget(deadline)
    models = audio.load(directory, adapter, stamp["adapter"])
    replay = []
    for row in records:
        ids = [i - row["lo"] for i in selected if row["lo"] <= i < row["hi"]]
        if ids:
            j = row["block"]
            waves, counts, _ = signals(manifest, parts, j)
            s = slice(row["lo"] - starts[j], row["hi"] - starts[j])
            values, errors = audio.encode(models, waves[s], counts[s], deadline, ids)
            shard(stamp, row, values)
            replay.append({
                "lo": row["lo"], "hi": row["hi"],
                "errors": {str(row["lo"] + i): v for i, v in errors.items()},
            })
    audio.budget(deadline)
    if sorted(int(k) for r in replay for k in r["errors"]) != selected:
        raise ValueError("Incomplete Persian replay")
    write_once(FEATURES, {
        "inputs": stamp, "rows": offset, "ticks": int(ticks.sum()),
        "shards": records, "replay": replay,
    })
    print("sealed", len(records), offset, digest(FEATURES), flush=True)


def views(stamp, manifest):
    frozen = committed(FEATURES)
    old = committed(data.SPEECH)
    anchors = old["groups"]["old"]
    if (
        frozen["inputs"] != stamp or frozen["rows"] != data.N
        or frozen["ticks"] != manifest["ticks"] or not frozen["replay"]
        or old["source"] != stamp["manifest"] or old["rows"] != data.N
        or anchors["inputs"] != listen.features.signature("old")
    ):
        raise ValueError("Different encoder, source or anchor features")
    widths = listen.features.GROUPS["old"]
    arrays = {
        k: np.empty((data.N, widths[k] if k in bank.SHARED else 2560), np.float32)
        for k in VIEWS
    }
    offset = 0
    for j, (row, sha) in enumerate(zip(manifest["blocks"], anchors["blocks"], strict=True)):
        path = data.ROOT / "complete_features" / "old" / f"{j:03d}.npz"
        meta = anchors["inputs"] | {"source": row, "number": j}
        values, actual = listen.features.packet(path, "old", row["n"], meta)
        if actual != sha:
            raise ValueError("Changed frozen Persian anchors")
        for key in bank.SHARED:
            arrays[key][offset : offset + row["n"]] = values[key]
        offset += row["n"]
    end = 0
    for row in frozen["shards"]:
        if row["lo"] != end or not end < row["hi"] <= data.N:
            raise ValueError("Missing, overlapping or reordered shards")
        values, _ = shard(stamp, row)
        for key in audio.KEYS:
            arrays[key][end : row["hi"]] = values[key]
        end = row["hi"]
    if end != offset or end != data.N:
        raise ValueError("Incomplete Persian coverage")
    return arrays


@torch.inference_mode()
def predict(fit, arrays, part):
    choice, meta = fit["models"]["cross"], fit["metadata"]
    best = base.chosen(choice)
    power = reader.CONFIG["exponents"][best]
    projected = []
    for key in VIEWS:
        root = base.pool.ROOT if key in bank.SHARED else bank.ROOT
        basis = listen.legacy.stream.basis(root / "pca" / f"{key}.npz", meta["projection"][key])
        view = base.pca.reduce(basis, arrays[key], power)
        audio.pool._array(view, np.float32, (len(part["actors"]), reader.RANK))
        projected.append(view)
    x = torch.from_numpy(np.concatenate(projected, axis=1))
    trials = []
    for expected in choice["cases"][best]:
        net, info = reader.restore(base.prior, "cross", best, expected["seed"], meta, base.CFG)
        if info != expected:
            raise ValueError("Mismatched reader or temperature")
        scores = base.prior.estimate(net, x, part, info["inverse_temperature"])
        trials.append(np.stack([scores[k] for k in reader.NAMES]))
    return np.stack(trials)


def capture(fit, stamp, manifest, build):
    locked = None if build else committed(PRED)
    if not build and not audio.pool.identifier(locked["sha"]):
        raise ValueError("Missing committed Persian prediction digest")
    earlier = committed(data.PRED)
    if build and (PRED.exists() or RESULT.exists()):
        raise ValueError("Already captured")
    if earlier["inputs"] != listen.marker() or earlier["shape"] != [3, 4, 8, data.N, 8]:
        raise ValueError("Changed frozen baseline inputs")
    meta = {"features": pin(FEATURES), "earlier": pin(data.PRED), "fit": stamp["fit"]}
    part = schedule(manifest)
    x = predict(fit, views(stamp, manifest), part)
    listen.audit(x, part)
    values = {"cross": x}
    for name in BASELINES:
        values[name] = listen.read(name, earlier["inputs"], earlier["arrays"][name])
        listen.audit(values[name], part)
    _, sha = archive(ROOT / "predictions", meta, {"logits": x}, None if build else locked["sha"])
    receipt = {
        "inputs": meta, "sha": sha, "shape": list(x.shape),
        "schedule": manifest["inputs"]["schedule"],
        "logits": {k: data.fingerprint(v) for k, v in values.items()},
    }
    if build:
        write_once(PRED, receipt)
    elif locked != receipt:
        raise ValueError("Different calibrated logits or histories")
    print("captured" if build else "verified", list(x.shape), digest(PRED), flush=True)
    return values, part


def metrics(values, y, actors, previous):
    models = {}
    primary = {}
    for name in ("cross", *BASELINES):
        models[name] = {}
        for j, control in enumerate(reader.NAMES):
            pair = prior.analyze(values[name][:, j], y, actors)
            models[name][control] = pair[0]
            if control == "self":
                primary[name] = pair
        if name in BASELINES and models[name] != previous["models"][name]:
            raise ValueError("The prior Persian scores did not reproduce")
    cfg = prior.CFG["uncertainty"]
    totals = primary["cross"][1][:, :, 0]
    weights, dropped = prior.draws(totals, cfg["draws"], cfg["seed"])
    support = {
        "counts": totals.sum(axis=0).astype(int).tolist(), "clips": len(y),
        "speakers": len(totals), "order": list(data.ROLES), "full_indices": list(data.AXES),
        "bootstrap_speakers": len(weights), "resampled": dropped, "draw_hash": data.fingerprint(weights),
    }
    if (
        any(previous[k] != v for k, v in support.items())
        or prior.compare(primary["gated"], primary["late"], weights) != previous["contrasts"]["late"]
    ):
        raise ValueError("The prior Persian speaker bootstrap did not reproduce")
    contrasts = {
        name + ".self": prior.compare(primary["cross"], primary[name], weights)
        for name in BASELINES
    }
    return support | {"models": models, "contrasts": contrasts}


def score(cfg, fit, stamp, manifest):
    if RESULT.exists():
        raise ValueError("Already scored")
    values, part = capture(fit, stamp, manifest, False)
    if pin(data.RESULT) != cfg["pins"][data.RESULT.name]:
        raise ValueError("Different Persian baseline release")
    previous = committed(data.RESULT)
    _, entries = data.selected()
    if (
        previous["predictions"] != digest(data.PRED)
        or previous["code"] != digest(Path(prior.__file__))
        or data.identity(entries) != manifest["inputs"]
        or any(not np.array_equal(x, part[k]) for k, x in data.schedule(entries).items())
    ):
        raise ValueError("Wrong label order or scoring implementation")
    y = np.array([e.label for e in entries], np.int32)
    result = metrics(values, y, part["actors"], previous)
    if (
        result["counts"] != cfg["score"]["support"]
        or result["full_indices"] != cfg["score"]["full_indices"]
    ):
        raise ValueError("Different target support")
    write_once(RESULT, result | {
        "plan": PLAN_SHA, "predictions": pin(PRED), "source": digest(data.RESULT),
        "main": cfg["primary"], "scope": cfg["scope"], "previous_overlap": data.N,
        "duplicates_dropped": manifest["excluded"], "scale_claim": False, "promote": False,
    })
    print("scored", len(entries), digest(RESULT), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("features", "seal", "capture", "verify", "score"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    acoustic = args.stage in ("features", "seal")
    if acoustic and (not args.seconds or args.seconds < 1):
        parser.error("features and seal require a positive --seconds budget")
    if not acoustic and args.seconds is not None:
        parser.error("--seconds is for bounded audio extraction and replay")
    start = monotonic()
    runtime()
    cfg, fit, stamp = contract()
    manifest, parts = source()
    if acoustic:
        try:
            extract(stamp, manifest, parts, args.checkpoint, start + args.seconds, args.stage == "seal")
        except audio.Paused as exc:
            print("paused", exc, flush=True)
        return
    if args.stage == "score":
        score(cfg, fit, stamp, manifest)
    else:
        capture(fit, stamp, manifest, args.stage == "capture")


if __name__ == "__main__":
    main()

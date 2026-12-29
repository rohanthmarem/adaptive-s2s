from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_gated_morgan as transfer
from scripts import v6_persian as data
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

legacy = transfer.legacy
pool = transfer.pool
GROUPS = {"old": legacy.views.PLAN["widths"]} | {
    k: {k + str(t): 2048 for t in taps} for k, taps in pool.TAPS.items()
}
HERE = Path("scripts/v6_persian_pool.py")


def specification():
    proto = data.protocol()
    encoding = proto["encoding"]
    if (
        encoding["models"] != transfer.fit.ARMS
        or list(legacy.CONTROLS) != encoding["controls"]
        or legacy.model_names() != encoding["baselines"]
        or set(pool.ORIGINAL) - GROUPS["old"].keys()
        or GROUPS["raw"] | GROUPS["wf"]
        != {k: v for k, v in pool.WIDTHS.items() if k not in pool.ORIGINAL}
    ):
        raise ValueError("The paired representation protocol changed")
    return proto


def require(build):
    if not pool.FIT.is_file() or set(committed(pool.FIT)["models"]) != set(transfer.fit.ARMS):
        raise ValueError("Incomplete listener fits")
    if build and (data.PRED.exists() or data.SPEECH.exists()):
        raise ValueError("Persian features already sealed")


def validate(name, arrays, n):
    if (
        name not in GROUPS
        or n <= 0
        or set(arrays) != set(GROUPS[name])
        or any(
            x.dtype != np.float32 or x.shape != (n, GROUPS[name][k]) or not np.isfinite(x).all()
            for k, x in arrays.items()
        )
    ):
        raise ValueError("Invalid acoustic views")


def packet(path, name, n, meta, factory=None):
    if path.is_symlink() or path.with_suffix(".json").is_symlink():
        raise ValueError("Unexpected speech feature link")
    value = pool.audio.block(path, meta, factory is not None)
    if value is None:
        calculated = factory()
        validate(name, calculated, n)
        save(path, meta, calculated)
        value = pool.audio.block(path, meta, False)
        if any(not np.array_equal(x, value[k]) for k, x in calculated.items()):
            raise ValueError("Reopened feature arrays differ")
    validate(name, value, n)
    return value, digest(path)


def require_source(row, waves, ticks, sha):
    if (
        row != {"sha": sha, "n": len(waves), "ticks": int(ticks.sum())}
        or ticks.dtype != np.int32
        or ticks.shape != (len(waves),)
        or not len(waves)
        or ticks.min() <= 0
        or any(
            w.dtype != np.float32 or w.shape != (t * 1280,) or not np.isfinite(w).all()
            for t, w in zip(ticks, waves, strict=True)
        )
    ):
        raise ValueError("Incomplete Persian signal block")


def source():
    specification()
    parts, entries = data.selected()
    manifest = committed(data.MANIFEST)
    if (
        len(manifest["blocks"]) != len(parts)
        or manifest["inputs"] != data.identity(entries)
        or manifest["rows"] != len(entries)
        or torch.get_num_threads() != 1
    ):
        raise ValueError("Data version or scheduling mismatch")
    return parts, entries, manifest


def signature(name):
    if name not in GROUPS:
        raise ValueError("Unknown acoustic group")
    return {
        "group": name,
        "input": digest(data.MANIFEST),
        "code": digest(HERE),
        "legacy": legacy.signature(),
        "gated": transfer.evidence("raw" if name == "old" else name),
        "adapters": digest(transfer.HERE),
    }


def network(name):
    if name == "old":
        models = {k: legacy.pool.previous.seal.load_encoder(k).eval() for k in legacy.INNOVATION}
        models["speech"] = legacy.bank.runtime.build(True).eval()
        return models
    return pool.model_for(name)


def encode_turns(context, frames, ticks, name):
    counts = pool.audio.valid_ticks(ticks) * 4
    cap = pool.LIMITS["frames_per_batch"]
    if counts.max() <= cap:
        return pool.encode(context, frames, ticks, name)
    parts = pool.audio.sequences(frames, ticks)
    result = {key: np.empty((len(parts), width), np.float32) for key, width in GROUPS[name].items()}
    regular = np.flatnonzero(counts <= cap)
    if regular.size:
        short = np.concatenate([parts[i] for i in regular])
        for key, x in pool.encode(context, short, ticks[regular], name).items():
            result[key][regular] = x
    for i in np.flatnonzero(counts > cap):
        state = None
        hidden = {k: [] for k in pool.TAPS[name]}
        for tick in torch.from_numpy(parts[i]).float().split(4):
            layers, state = context.step(tick[None], state)
            for k, x in zip((4, 8, 12, 16), layers, strict=True):
                if k in hidden:
                    if x.shape != (1, 4, 1024) or x.dtype != torch.float32:
                        raise ValueError("Invalid streamed hidden state")
                    hidden[k].append(x[0])
        for k, values in hidden.items():
            full = torch.cat(values).numpy()
            result[name + str(k)][i] = pool.audio.src.features.pool(full, counts[i : i + 1])[0]
    pool.validate(result, name, len(parts))
    return result


def extract(name, parts, manifest, j, models):
    waves, ticks, _, sha = data.block(parts, manifest["inputs"], j)
    require_source(manifest["blocks"][j], waves, ticks, sha)
    if name == "old":
        return legacy.front_end(waves, ticks, models)
    stem, context = models
    frames = pool.audio.convolve(waves, ticks, stem, "cpu", pool.LIMITS["batch"])
    return encode_turns(context, frames, ticks, name)


@torch.inference_mode()
def collect(name, parts, manifest, deadline=None, materialize=False):
    build = deadline is not None
    require(build)
    meta = signature(name)
    models = None
    records = []
    chunks = []
    for j, row in enumerate(manifest["blocks"]):
        path = data.ROOT / "complete_features" / name / f"{j:03d}.npz"
        stamp = meta | {"source": row, "number": j}
        if build and not path.exists() and not path.with_suffix(".json").exists():
            if time.monotonic() >= deadline:
                print("paused", name, j, len(parts), flush=True)
                return None
            if models is None:
                models = network(name)

        def build_chunk(index=j, networks=models):
            return extract(name, parts, manifest, index, networks)

        array, sha = packet(path, name, row["n"], stamp, build_chunk if build else None)
        records.append(sha)
        if materialize:
            chunks.append(array)
        if build and models is not None:
            print(name, j + 1, len(parts), flush=True)
    if signature(name) != meta or len(set(records)) != len(parts):
        raise ValueError("Feature extraction changed or duplicated a recording block")
    merged = None
    if materialize:
        merged = {k: np.concatenate([x[k] for x in chunks]) for k in GROUPS[name]}
        validate(name, merged, data.N)
    return merged, {"inputs": meta, "blocks": records}


def feature_set(materialize=False):
    parts, entries, manifest = source()
    features = {}
    records = {}
    for group in GROUPS:
        features[group], records[group] = collect(group, parts, manifest, materialize=materialize)
    return (
        features,
        entries,
        {"source": digest(data.MANIFEST), "rows": len(entries), "groups": records},
    )


def main(command, seconds):
    if command in GROUPS:
        require(True)
        if not seconds or seconds < 1:
            raise ValueError("Use a positive timing budget")
        parts, _, manifest = source()
        group = collect(command, parts, manifest, time.monotonic() + seconds)
        if group is not None:
            print("complete", command, len(group[1]["blocks"]))
        return
    require(command == "seal")
    report = feature_set()[2]
    if command == "seal":
        write_once(data.SPEECH, report)
    elif command != "verify" or report != committed(data.SPEECH):
        raise ValueError("Persian feature replay differs")
    print(command, digest(data.SPEECH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=[*GROUPS, "seal", "verify"])
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.command, args.seconds)

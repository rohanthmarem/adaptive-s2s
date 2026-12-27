import argparse
import importlib.metadata
import io
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

from scripts.policy_prosem import (
    ARMS, DESIGN, FRAMES, LABELS, MANIFESTS, OUT, PLAN, READERS, ROOT, SIZES, check_targets,
    digest, fingerprint, load_predictions, output_path, read, score_intents,
)

THREADS = (
    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)
AUDIO = PLAN.with_name("prosem_audio.json")


def commit_check(path):
    payload = subprocess.run(
        ["git", "show", "HEAD:" + str(path.relative_to(ROOT))],
        cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=6,
    ).stdout
    if payload != path.read_bytes():
        raise ValueError("The registered design or selection has changed since commit")


def sources():
    scripts = [ROOT / "scripts" / f"policy_prosem{suffix}.py" for suffix in ("", "_run", "_features", "_models")]
    assets = [DESIGN, PLAN, AUDIO, *scripts]
    return {str(p.relative_to(ROOT)): digest(p) for p in assets}


def versions():
    return {
        "python": platform.python_version(),
        **{name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "scipy", "threadpoolctl")},
    }


def verify_design():
    from scripts.policy_prosem_features import VIEWS
    from scripts.policy_prosem_models import FOREST_SEED, RECIPES, REGULARIZATION

    for name in sources():
        commit_check(ROOT / name)
    plan, design = read(PLAN), read(DESIGN)
    population = plan["dataset"]
    if (
        read(AUDIO)["plan"] != digest(PLAN)
        or tuple(population["labels"]) != LABELS or tuple(population["speakers"]) != READERS
        or tuple(plan["audio"]["other_controls"]) != ARMS
        or {s: d["rows"] for s, d in population["splits"].items()} != SIZES
        or (plan["audio"]["frame_ms"], plan["audio"]["channels"]) != (20, 42)
        or tuple(design["classes"]) != LABELS or tuple(design["recipe_order"]) != RECIPES
        or design["views"] != {arm: list(VIEWS[arm]) for arm in ARMS}
        or design["kernel_settings"] != {k: list(v) for k, v in REGULARIZATION.items()}
        or design["tree_seed"] != FOREST_SEED
    ):
        raise ValueError("Unrecognized source or experiment definition")
    return population["splits"]


def immutable(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Existing {path.name} differs")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".partial")
        temp.write_bytes(content)
        temp.replace(path)
    return digest(path)


def freeze(path, report):
    return immutable(path, (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def archive(path, arrays):
    import numpy as np

    if any(np.asarray(x).dtype.hasobject for x in arrays.values()):
        raise ValueError("Expected a numeric model or fixed-width keys")
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    return immutable(path, stream.getvalue())


@dataclass
class Panel:
    keys: object
    lengths: object
    frames: object
    signature: str
    labels: object = None
    groups: object = None

    def rows(self):
        offset = 0
        for length in self.lengths:
            end = offset + int(length)
            yield self.frames[offset:end]
            offset = end

    def metadata(self):
        return {"sha256": self.signature, "count": len(self.keys), "key_order": fingerprint(self.keys.tolist())}


def load_panel(reader, split, sizes, *, released=False):
    if reader not in READERS or split not in SIZES or split == "test" and not released:
        raise ValueError("No access to this input partition")
    import numpy as np
    path = FRAMES / f"{reader}_{split}.npz"
    fields = {"keys", "lengths", "frames"}
    if split != "test":
        fields.update(("labels", "groups"))
    signature = digest(path)
    if signature != read(AUDIO)["inputs"][reader][split]["frames"]:
        raise ValueError("Wrong source frame checksum")
    with np.load(path, allow_pickle=False) as file:
        if len(file.files) != len(fields) or set(file.files) != fields:
            raise ValueError("Unexpected input fields")
        panel = Panel(signature=signature, **{name: file[name] for name in fields})
    if digest(path) != signature:
        raise ValueError("Changed input during read")
    size = SIZES[split]
    if (
        panel.keys.shape != (size,) or panel.keys.dtype != np.dtype("U64") or len(set(panel.keys.tolist())) != size
        or not all(panel.keys.tolist()) or panel.lengths.shape != (size,) or panel.lengths.dtype != np.int64
        or (panel.lengths <= 0).any() or (panel.lengths % 4).any()
        or panel.frames.shape != (int(panel.lengths.sum()), 42) or panel.frames.dtype != np.float32
        or not np.isfinite(panel.frames).all()
    ):
        raise ValueError("Invalid recording keys, 20 ms frame lengths or acoustic array")
    if split != "test":
        if (
            panel.labels.shape != (size,) or panel.labels.dtype != np.int64
            or panel.groups.shape != (size,) or panel.groups.dtype != np.dtype("U64")
        ):
            raise ValueError("Invalid training labels")
        grouped = check_targets(panel.keys.tolist(), panel.labels.tolist(), panel.groups.tolist())
        lengths = [len(indices) for indices in grouped.values()]
        if (
            len(lengths) != sizes[split]["phrases"]
            or sum(n * (n - 1) // 2 for n in lengths) != sizes[split]["pairs"]
        ):
            raise ValueError("Incomplete phrase groups")
    return panel


def export(reader, split, arm, keys, logits):
    import numpy as np

    path = output_path(reader, split, arm)
    scores = np.asarray(logits, dtype=np.float32)
    if scores.shape != (SIZES[split], len(LABELS)) or not np.isfinite(scores).all():
        raise ValueError("Expected all seven logits for each recording")
    stamp = archive(path, {"keys": keys, "logits": scores})
    return {path.name: {"sha256": stamp, "key_order": fingerprint(keys.tolist())}}


def choose(candidates):
    from scripts.policy_prosem_models import RECIPES

    return max(RECIPES, key=lambda name: (candidates[name]["macro_f1"], candidates[name]["concordance"]))


def train_reader(reader, sizes):
    import numpy as np

    from scripts.policy_prosem_features import describe
    from scripts.policy_prosem_models import RECIPES, fit, forecast, freeze_model

    train, dev = (load_panel(reader, split, sizes) for split in ("train", "dev"))
    if set(train.keys) & set(dev.keys) or set(train.groups) & set(dev.groups):
        raise ValueError("Repeated recording or phrase in development")
    report = {"train": train.metadata(), "dev": dev.metadata(), "arms": {}}
    training = [describe(row) for row in train.rows()]
    evaluation = [describe(row) for row in dev.rows()]
    exports = {}
    for arm in ARMS:
        state = fit(training, train.labels, arm)
        forecasts = [forecast(x, arm, state) for x in evaluation]
        scores, matrices = {}, {}
        for candidate in RECIPES:
            logits = np.stack([x[candidate] for x in forecasts])
            metrics = score_intents(dev.keys, dev.labels, dev.groups, dev.keys, logits, lengths=dev.lengths)
            scores[candidate] = {k: metrics[k] for k in ("macro_f1", "concordance", "both_correct", "accuracy")}
            matrices[candidate] = logits
        winner = choose(scores)
        frozen = freeze_model(state, winner)
        path = OUT / f"{reader}_{arm}_model.npz"
        checksum = archive(path, frozen)
        with np.load(path, allow_pickle=False) as file:
            saved = {k: file[k] for k in file.files}
        replay = np.stack([forecast(row, arm, saved, winner) for row in evaluation])
        if not np.array_equal(replay, matrices[winner]):
            raise ValueError("Serialized single-recording readout differs from candidate")
        exports.update(export(reader, "dev", arm, dev.keys, replay))
        report["arms"][arm] = {
            "method": winner, "model": checksum, "features": len(saved["center"]),
            "scaler": fingerprint([saved[k].tolist() for k in ("center", "inverse", "weight")]),
            "dev": scores,
        }
        print(reader, arm, winner, "dev", scores[winner], flush=True)
        del state, saved, frozen
    return report, exports


def train(sizes):
    before = sources()
    readers, exports = {}, {}
    for reader in READERS:
        readers[reader], files = train_reader(reader, sizes)
        exports.update(files)
    if before != sources():
        raise ValueError("Implementation changed during selection")
    report = {
        "source": before, "versions": versions(), "labels": list(LABELS), "readers": readers, "exports": exports,
    }
    print("selection", freeze(MANIFESTS["dev"], report), flush=True)


def test_reader(target, source, selected, sizes):
    import numpy as np

    from scripts.policy_prosem_features import describe
    from scripts.policy_prosem_models import forecast

    if target == source or set((target, source)) != set(READERS):
        raise ValueError("Expected cross-reader transfer")
    models = {}
    for arm in ARMS:
        path = OUT / f"{source}_{arm}_model.npz"
        record = selected["arms"][arm]
        if digest(path) != record["model"]:
            raise ValueError("Changed frozen readout")
        with np.load(path, allow_pickle=False) as file:
            models[arm] = ({key: file[key] for key in file.files}, record["method"])
    held = load_panel(target, "test", sizes, released=True)
    predictions = {name: [] for name in ARMS}
    for frames in held.rows():
        row = describe(frames)
        for name in ARMS:
            model, recipe = models[name]
            predictions[name].append(forecast(row, name, model, recipe))
    exports = {}
    for name in ARMS:
        exports.update(export(target, "test", name, held.keys, predictions[name]))
    return held.metadata() | {"source_reader": source}, exports


def transfer(sizes, *, released):
    if not released:
        raise ValueError("Test predictions require an explicit release")
    commit_check(MANIFESTS["dev"])
    selection = read(MANIFESTS["dev"])
    if selection["source"] != sources() or selection["versions"] != versions():
        raise ValueError("Unregistered implementation or runtime")
    stored = digest(MANIFESTS["dev"])
    releases, exports = {}, {}
    for target, source in zip(READERS, reversed(READERS), strict=True):
        releases[target], files = test_reader(target, source, selection["readers"][source], sizes)
        exports.update(files)
    if digest(MANIFESTS["dev"]) != stored or selection["source"] != sources():
        raise ValueError("Changed release inputs")
    report = {"selection": stored, "labels": list(LABELS), "readers": releases, "exports": exports}
    print("predictions", freeze(MANIFESTS["test"], report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "predict", "verify-dev", "verify-test"))
    parser.add_argument("--released", action="store_true")
    args = parser.parse_args()
    if args.stage in ("predict", "verify-test") and not args.released:
        parser.error("Test inputs require explicit release")
    os.environ.update(dict.fromkeys(THREADS, "1"))
    from threadpoolctl import threadpool_limits

    sizes = verify_design()
    with threadpool_limits(limits=1):
        if args.stage == "train":
            train(sizes)
        elif args.stage == "predict":
            transfer(sizes, released=args.released)
        else:
            split = args.stage.split("-")[-1]
            manifest = read(MANIFESTS[split])
            for reader in READERS:
                for arm in ARMS:
                    keys, scores = load_predictions(reader, split, arm=arm)
                    if fingerprint(keys.tolist()) != manifest["readers"][reader].get(
                        "key_order", manifest["readers"][reader].get("dev", {}).get("key_order")
                    ):
                        raise ValueError("Export order differs from source")
            print(split, len(manifest["exports"]), digest(MANIFESTS[split]))


if __name__ == "__main__":
    main()

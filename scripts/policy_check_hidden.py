from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
from policy_check_data import DATA, DEST, digest, read_split
from v6_conversations import identities, inventory

ROOT = Path("out/encoder_v6")
CACHE = DEST / "frozen"
ENCODERS = {
    "code23": "code23/pretrained.pt",
    "gain10": "gain10_dev/gain10_17.pt",
    "code67": "code67/pretrained.pt",
    "plain67": "plain67/pretrained.pt",
    "random": None,
}
INDICES = ("ami_pilot", "ami_sbc", "dialogue")


def cpu():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def audit_index(index, approved):
    allowed = {r["meeting"]: r for r in approved}
    unique, included = set(), []
    for key, record in index["records"].items():
        name = key.removesuffix(".Mix-Headset")
        row = allowed.get(name)
        if not row or row["source"] != record["source"] or row["split"] != "train":
            raise ValueError(f"Unapproved pretraining source {key}")
        if row.get("audio_sha256", record["sha256"]) != record["sha256"] or record["sha256"] in unique:
            raise ValueError(f"Incorrect or repeated pretraining recording {key}")
        unique.add(record["sha256"])
        included.append(row)
    if not included or len(included) != len({r["meeting"] for r in included}):
        raise ValueError("Invalid pretraining inventory")
    return included


def exposure(entries, training):
    records = {r["meeting"] for r in training}
    people = set().union(*(identities(r) for r in training))
    result = {}
    for row in entries:
        name = row["meeting"]
        if name in records:
            result[name] = "recording"
        elif people & identities(row):
            result[name] = "speaker_only"
        else:
            result[name] = "unseen"
    return result


def provenance(name, root=ROOT):
    import torch

    path = root / ENCODERS[name]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    info = {"encoder_sha256": digest(path), "width": checkpoint["config"]["width"]}
    if checkpoint["config"]["features"] != 42 or "conversation" in checkpoint:
        raise ValueError("Expected the 42-channel backbone without dialogue supervision")
    if name == "gain10":
        parent = root / "pre10/pretrained.pt"
        data = root / "gain.npz"
        recipe = json.loads((root / "gain10/gain10_17.json").read_text())
        if (
            digest(parent) != checkpoint["init_sha"]
            or digest(data) != checkpoint["data_sha"]
            or recipe["cue_index_sha"]
            or recipe["podcast_targets"]
            or any(recipe[k] != checkpoint[k] for k in ("init_sha", "data_sha"))
        ):
            raise ValueError("Actor adaptation lineage changed")
        with np.load(data) as labels:
            sources = Counter(str(key).split("_")[0] for key in labels["ids"])
            if set(sources) != {"cremad", "ravdess"}:
                raise ValueError("Unrecognized actor supervision")
        info.update(actors=dict(sources), init_sha256=digest(parent), data_sha256=checkpoint["data_sha"])
        checkpoint = torch.load(parent, map_location="cpu", weights_only=True)
    pre = checkpoint["pretraining"]
    if pre.get("base_initialization"):
        raise ValueError("Unaudited pretraining ancestry")
    indices = {digest(p): p for p in (root / folder / "shards/ssl.json" for folder in INDICES)}
    index = json.loads(indices[pre["index_sha"]].read_text())
    entries = audit_index(index, inventory()[0])
    info.update(
        index_sha256=pre["index_sha"],
        meetings=sorted(r["meeting"] for r in entries),
        counts=dict(Counter(r["source"] for r in entries)),
        teachers={"speech": index["wavlm"], "affect": index["teacher"]},
    )
    return info, entries


def checked_blocks(blocks):
    complete = []
    for x in blocks:
        if x.ndim != 2 or x.shape[1] != 42 or not 4 <= len(x) <= 256:
            raise ValueError("Expected one to 64 complete ticks of a causal speech unit")
        part = np.ascontiguousarray(x[: len(x) // 4 * 4], dtype="<f4")
        if not np.isfinite(part).all():
            raise ValueError("Invalid causal frames")
        complete.append(part)
    return complete


def encode(model, blocks, sizes, batch=32):
    import torch

    from adaptive_s2s.affect_onnx import OnnxTicks

    if isinstance(model, OnnxTicks):
        with torch.inference_mode():
            return np.concatenate(
                [model.encode(torch.from_numpy(b.copy())[None])[0][0].numpy() for b in blocks]
            )
    if model.training or next(model.parameters()).device.type != "cpu":
        raise ValueError("Use an immutable CPU evaluation model")
    offsets = np.r_[0, sizes.cumsum()]
    output = np.empty((offsets[-1], model.cfg.width), np.float32)
    order = sizes.argsort(kind="stable")
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            ids = order[start : start + batch]
            x = np.zeros((len(ids), 4 * sizes[ids[-1]], 42), np.float32)
            for i, row in enumerate(ids):
                x[i, : len(blocks[row])] = blocks[row]
            hidden = model.encode(torch.from_numpy(x))[0].numpy()
            for i, row in enumerate(ids):
                output[offsets[row] : offsets[row + 1]] = hidden[i, : sizes[row]]
    return output


class FrozenCache:
    def __init__(self, name, *, root=ROOT, cache=CACHE):
        if isinstance(name, Path):
            from adaptive_s2s.affect_runtime import AffectRuntime

            self.path = name / "ticks.onnx" if name.is_dir() else name
            sha = digest(self.path)
            self.model = AffectRuntime.load(name).model
            if self.model.cfg.features != 42:
                raise ValueError("Requires an encoder using 42 causal features")
            self.info = {"encoder_sha256": sha, "width": self.model.cfg.width}
            self.training = None
        elif name == "random":
            import torch

            from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(17)
                model = StreamingAffect(EncoderConfig(width=320, layers=9, dropout=0.16))
            self.model = model.requires_grad_(False).eval()
            sha = hashlib.sha256()
            for value in self.model.state_dict().values():
                sha.update(value.numpy())
            self.info = {"encoder_sha256": sha.hexdigest(), "width": 320, "counts": {}, "meetings": []}
            self.training = []
        else:
            self.info, self.training = provenance(name, root)
            self.path = root / ENCODERS[name]
            self.model = None
        self.cache = cache / "steps" / self.info["encoder_sha256"]

    def steps(self, inputs):
        blocks = checked_blocks(inputs)
        sizes = np.array([len(b) // 4 for b in blocks], dtype="<i8")
        source = hashlib.sha256(sizes.tobytes())
        for b in blocks:
            source.update(b)
        path = self.cache / (source.hexdigest() + ".npz")
        if path.exists():
            with np.load(path) as data:
                hidden = data["hidden"]
        else:
            if self.model is None:
                from adaptive_s2s.affect_runtime import AffectRuntime

                if digest(self.path) != self.info["encoder_sha256"]:
                    raise ValueError("Frozen encoder changed")
                self.model = AffectRuntime.load(self.path).model
            hidden = encode(self.model, blocks, sizes)
        if hidden.shape != (sizes.sum(), self.info["width"]) or not np.isfinite(hidden).all():
            raise ValueError("Corrupt hidden sequence")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part.npz")
            np.savez(tmp, hidden=hidden)
            tmp.replace(path)
        return np.split(hidden, sizes.cumsum()[:-1])


def segments(rows, path):
    for meeting, members in groupby(rows, key=lambda r: r["meeting"]):
        frames = np.load(path / f"{meeting}.npy", mmap_mode="r")
        group = list(members)
        blocks = [frames[r["start"] : r["end"]] for r in group]
        if any(len(x) != r["end"] - r["start"] for r, x in zip(group, blocks, strict=True)):
            raise ValueError("Recording does not contain the requested interval")
        yield group, blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=ENCODERS)
    parser.add_argument("--scene", action="store_true")
    args = parser.parse_args()
    cpu()
    if args.scene:
        from policy_check_ami import frame_path, observations

        rows, _ = observations("scene_train")
        path = frame_path("scene_train")
    else:
        rows, _ = read_split(DEST, "train")
        path = DATA / "causal"
    for name in args.models:
        cache = FrozenCache(name)
        print(name, cache.info["counts"], flush=True)
        for records, blocks in segments(rows, path):
            steps = cache.steps(blocks)
            print(name, records[0]["meeting"], len(steps), sum(map(len, steps)), flush=True)


if __name__ == "__main__":
    main()

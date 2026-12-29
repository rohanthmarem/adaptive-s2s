import argparse
import hashlib
import json
import os
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import torch

from scripts import v6_expressive_audio as audio
from scripts import v6_expressive_features as features
from scripts.v6_cache import digest


PLAN_BLOB = "38b6c2feb8b23a59af852428fdb5c04584b73d69"
BASE = Path(__file__).resolve().parents[1]
SPEC = features.SPEC
COUNT = SPEC["source"]["recordings"]
SHARDS = SPEC["source"]["shards"]
COLUMNS = SPEC["archive"]["arrays"]
VECTORS = {key: size for key, size in COLUMNS.items() if type(size) is int}


def signature(seal):
    return {
        "audio_seal": seal,
        "plan": audio.pinned(features.PLAN, PLAN_BLOB),
        "registered": {key: audio.pinned(BASE / key, blob) for key, blob in SPEC["git_blobs"].items()},
        "extractor": digest(Path(features.__file__)),
        "writer": digest(Path(__file__)),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cpu": os.uname().machine,
    }


def select(manifest, targets):
    actors = {audio.sha(uid.encode()): actor for uid, (actor, _, _) in targets.items()}
    groups = defaultdict(list)
    for row in manifest["records"]:
        actor = actors.get(row["uid_sha256"])
        if actor not in audio.pairs.ACTORS:
            raise ValueError("Unmatched Stage B identity")
        if not features.requires_stream(row["samples"], True):
            groups[actor].append((row["samples"], row["pcm_sha256"]))
    chosen, budget = set(), 0
    for actor in audio.pairs.ACTORS:
        candidates = sorted(groups[actor])
        if len(candidates) < 2:
            raise ValueError("Incomplete speaker parity coverage")
        for samples, key in (candidates[0], candidates[-1]):
            chosen.add(key)
            budget += features.ticks(samples)
    if len(chosen) != features.LIMITS["recordings"] or budget > features.LIMITS["max_total_ticks"]:
        raise ValueError("Changed parity population or budget")
    return chosen


def approved(results, selected):
    if set(results) != selected or any(set(row) != set(features.ARMS) for row in results.values()):
        raise ValueError("Incomplete parity comparison")
    checks = [features.accept(item) for row in results.values() for item in row.values()]
    return all(checks)


def read_json(path, expected):
    if not path.is_file() or path.is_symlink() or not 0 < path.stat().st_size <= audio.MAX_SEAL:
        raise ValueError("Missing or invalid capture receipt")
    raw = path.read_bytes()
    if audio.sha(raw) != expected:
        raise ValueError("Capture receipt hash mismatch")
    return json.loads(raw)


def metadata(rows, allow_batch):
    lengths = [row["samples"] for row in rows]
    return {
        "pcm_sha256": np.asarray([r["pcm_sha256"] for r in rows], dtype="S64"),
        "samples": np.asarray(lengths, dtype=np.int64),
        "streamed": np.asarray([features.requires_stream(n, allow_batch) for n in lengths], dtype=bool),
    }


def block_hash(arrays, pin, index):
    state = hashlib.sha256(f"{pin}/{index}".encode())
    for name in sorted(COLUMNS):
        x = arrays[name]
        state.update(json.dumps([name, str(x.dtype), x.shape]).encode())
        state.update(np.ascontiguousarray(x).ravel().view(np.uint8))
    return np.frombuffer(state.digest(), dtype=np.uint8)


def validate(arrays, rows, pin, index, allow_batch):
    if set(arrays) != {*COLUMNS, "proof"}:
        raise ValueError("Incomplete frozen capture")
    for name, expected in metadata(rows, allow_batch).items():
        x = arrays[name]
        if x.dtype != expected.dtype or not np.array_equal(x, expected):
            raise ValueError("Different digest, length or processing policy")
    for name, width in VECTORS.items():
        x = arrays[name]
        if x.dtype != np.float32 or x.shape != (len(rows), width) or not np.isfinite(x).all():
            raise ValueError("Invalid frozen features")
    proof = arrays["proof"]
    if proof.dtype != np.uint8 or not np.array_equal(proof, block_hash(arrays, pin, index)):
        raise ValueError("Unverified shard contents")


def save(path, arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def read_block(path, rows, pin, index, allow_batch):
    limit = len(rows) * (4 * sum(VECTORS.values()) + 73) + 16384
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError("Missing or invalid capture shard")
    with zipfile.ZipFile(path) as archive:
        files = archive.infolist()
        if (
            len(files) != len(COLUMNS) + 1
            or sum(item.file_size for item in files) > limit
            or any(item.compress_type != zipfile.ZIP_STORED for item in files)
        ):
            raise ValueError("Unexpected capture archive")
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    validate(arrays, rows, pin, index, allow_batch)
    return arrays


class Capture:
    def __init__(self, seal, root=audio.ROOT):
        self.root = root
        self.folder = root / "capture"
        self.seal = seal
        self.source = signature(seal)
        manifest, targets = audio.load(root, seal)
        self.selected = select(manifest, targets)
        self.shards = [[] for _ in range(SHARDS)]
        self.keys = []
        for row in manifest["records"]:
            self.shards[row["position"][0]].append(row)
            self.keys.append(row["pcm_sha256"])
        if len(self.keys) != COUNT or len(set(self.keys)) != COUNT:
            raise ValueError("Unverified recording population")

    def path(self, index):
        return self.folder / f"capture-{index:02d}.npz"

    def clips(self, index):
        waves = audio.iter_pcm(self.seal, self.root, shard=index)
        for row, (key, pcm) in zip(self.shards[index], waves, strict=True):
            if key != row["pcm_sha256"] or len(pcm) != row["samples"] or audio.pcm_digest(pcm) != key:
                raise ValueError("Inconsistent sealed waveform")
            yield key, pcm

    def parity(self):
        path = self.folder / "parity.json"
        if path.exists():
            raise FileExistsError("Use the existing parity receipt")
        readers, weights = features.load()
        results = {}
        for index, rows in enumerate(self.shards):
            if not any(row["pcm_sha256"] in self.selected for row in rows):
                continue
            for key, pcm in self.clips(index):
                if key in self.selected:
                    results[key] = features.compare(readers, pcm)
        allowed = approved(results, self.selected)
        self.folder.mkdir(exist_ok=True)
        return audio.publish(path, {
            "source": self.source, "weights": weights, "results": results, "allow_batch": allowed,
        })

    def gate(self, pin):
        receipt = read_json(self.folder / "parity.json", pin)
        if receipt["source"] != self.source or receipt["allow_batch"] is not approved(receipt["results"], self.selected):
            raise ValueError("Stale or inconsistent parity receipt")
        return receipt

    def extract(self, index, pin, allowed, readers):
        rows = self.shards[index]
        arrays = metadata(rows, allowed)
        for name, width in VECTORS.items():
            arrays[name] = np.empty((len(rows), width), np.float32)
        for i, (_, pcm) in enumerate(self.clips(index)):
            views = features.predict(readers, pcm, allowed)
            for arm, name in (("small", "small"), ("pair", "pair24")):
                view = views[arm]
                for k, value in ((name, view.pooled), (arm + "_logits", view.logits)):
                    if value.shape != (VECTORS[k],) or value.dtype != np.float32:
                        raise ValueError("Changed listener geometry")
                    arrays[k][i] = value
        arrays["proof"] = block_hash(arrays, pin, index)
        validate(arrays, rows, pin, index, allowed)
        save(self.path(index), arrays)

    def run(self, pin, start=0, stop=SHARDS):
        if not 0 <= start < stop <= SHARDS:
            raise ValueError("Expected a nonempty half-open shard interval")
        gate = self.gate(pin)
        if (self.folder / "index.json").exists():
            raise ValueError("Already finalized, use verify")
        allowed = gate["allow_batch"]
        readers = None
        for index in range(start, stop):
            begin = time.monotonic()
            path = self.path(index)
            existing = path.exists()
            if not existing:
                if readers is None:
                    readers, weights = features.load()
                    if weights != gate["weights"]:
                        raise ValueError("Different listener weights or calibration")
                self.extract(index, pin, allowed, readers)
            rows = self.shards[index]
            read_block(path, rows, pin, index, allowed)
            print(json.dumps({
                "shard": index, "rows": len(rows), "reused": existing, "sha256": digest(path),
                "elapsed_seconds": round(time.monotonic() - begin, 3),
            }), flush=True)

    def finalize(self, pin, verify=None):
        gate = self.gate(pin)
        path = self.folder / "index.json"
        saved = None if verify is None else read_json(path, verify)
        records = []
        keys = []
        for index, rows in enumerate(self.shards):
            file = self.path(index)
            arrays = read_block(file, rows, pin, index, gate["allow_batch"])
            keys.extend(x.decode() for x in arrays["pcm_sha256"])
            records.append({
                "shard": index, "rows": len(rows), "streamed": int(arrays["streamed"].sum()),
                "sha256": digest(file),
            })
        if keys != self.keys:
            raise ValueError("Different ordered recording union")
        payload = {
            "source": self.source, "parity_sha256": pin, "weights": gate["weights"],
            "recordings": len(keys), "keys_sha256": audio.sha("".join(keys).encode()), "shards": records,
        }
        if verify is None:
            return audio.publish(path, payload)
        if saved != payload:
            raise ValueError("Different finalized archive")
        return verify


def main(argv=None):
    parser = argparse.ArgumentParser(description="Frozen Expresso features and calibrated predictions")
    parser.add_argument("--seal", required=True)
    parser.add_argument("--root", type=Path, default=audio.ROOT)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("parity")
    for name in ("capture", "finalize", "verify"):
        sub = modes.add_parser(name)
        sub.add_argument("--parity", required=True)
        if name == "capture":
            sub.add_argument("--start", type=int, default=0)
            sub.add_argument("--stop", type=int, default=SHARDS)
        if name == "verify":
            sub.add_argument("--index", required=True)
    args = parser.parse_args(argv)
    job = Capture(args.seal, args.root)
    if args.action == "parity":
        pin = job.parity()
        gate = job.gate(pin)
        rows = [d for row in gate["results"].values() for d in row.values()]
        print(json.dumps({
            "parity_sha256": pin, "allow_batch": gate["allow_batch"], "recordings": len(job.selected),
            "weights": gate["weights"], "maxima": {
                key: max(d[key] for d in rows) for key in rows[0] if key != "top_choice_identical"
            },
            "top_choice_identical": all(row["top_choice_identical"] for row in rows),
        }, sort_keys=True))
    elif args.action == "capture":
        job.run(args.parity, args.start, args.stop)
    else:
        pin = job.finalize(args.parity, getattr(args, "index", None))
        print(json.dumps({"index_sha256": pin, "recordings": len(job.keys)}))


if __name__ == "__main__":
    main()

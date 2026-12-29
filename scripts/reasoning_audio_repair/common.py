from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/reasoning/audio_repair/protocol.json"
WORK = ROOT / "out/reasoning_audio_repair"
PLAN = json.loads(CONFIG.read_bytes())
SOURCE = PLAN["source"]


class Rejected(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise Rejected(code)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def encoded(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def pin(value):
    return sha(encoded(value))


def rank(salt, key):
    return pin([PLAN["study"], salt, key])


def checkpoint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(directory, files):
    for name, target in files.items():
        path = directory / name
        require(path.is_file(), "asset_missing")
        if len(target) == 40:
            header = f"blob {path.stat().st_size}\0".encode()
            actual = hashlib.sha1(header + path.read_bytes()).hexdigest()
        else:
            actual = checkpoint(path)
        require(actual == target, "asset_changed")


def check_id(value):
    require(isinstance(value, str) and len(value) == 64
            and all(x in "0123456789abcdef" for x in value), "opaque_id")
    return value


def write_once(path, payload):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not path.is_symlink(), "symlink_output")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(temp, path)
            except FileExistsError:
                require(checkpoint(path) == sha(payload), "immutable_output")
        finally:
            temp.unlink(missing_ok=True)


def seal(path, kind, body):
    data = {"protocol": checkpoint(CONFIG), "kind": kind, "body": body}
    key = pin(data)
    write_once(path, encoded({**data, "sha256": key}) + b"\n")
    return key


def load(path, kind, expected=None):
    data = json.loads(path.read_bytes())
    key = data.pop("sha256")
    require(key == pin(data) and (expected is None or expected == key), "broken_seal")
    require(data["protocol"] == checkpoint(CONFIG) and data["kind"] == kind, "wrong_study")
    return data["body"]


def show(stats):
    print(encoded(stats).decode(), flush=True)


def ordered(keys, salt):
    return sorted(keys, key=lambda key: rank(salt, key))


def subset(keys, name):
    spec = PLAN["selection"][name]
    return ordered(keys, spec["salt"])[:spec["first"]]


def offline():
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "ARROW_IO_THREADS", "RAYON_NUM_THREADS"):
        os.environ[key] = "1"

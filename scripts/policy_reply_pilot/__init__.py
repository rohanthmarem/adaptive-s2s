import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/policy/spoken/paired"
WORK = ROOT / "out/policy_reply_pilot"
MAP = ROOT / "out/maptask"
TRAIN = MAP / "train"
PROTOCOL = EXP / "protocol.json"
LOCK = EXP / "lock.json"
MANIFEST = WORK / "train.jsonl"
OBSERVED = WORK / "heard.jsonl"
INTEGRITY = TRAIN / "integrity.json"
PACK = MAP / "qwen/train.npz"
FRAMES = MAP / "embeddings/train/frames"
HISTORY = MAP / "context/train.json"
COUNTRIES = Path("/usr/share/zoneinfo/iso3166.tab")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Existing {path.name} differs")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)


def source_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Changed source {path.name}")


def runtime():
    config = (EXP.parent / "protocol.json").read_text().partition('\n  "runtime": ')[2]
    values, _ = json.JSONDecoder().raw_decode(config)
    if stamp(values) != read(PROTOCOL)["runtime_sha256"]:
        raise ValueError("Changed first turn settings")
    return values

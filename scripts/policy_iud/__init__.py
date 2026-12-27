import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/policy/iud"
WORK = ROOT / "out/policy_iud"
SOURCE = WORK / "source"
TREE = SOURCE / "tree.json"
PROJECT = "KwekuYamoah/IUDvPP"
REVISION = "0e6cf9ecd51889fa81adb1fc15f0db30d3c455bf"
METADATA = "data/instructions_data/instructions_ambiguous_with_ids.json"
AUTHOR_SPLIT = (3, 13, 14, 17, 32)
SPLIT = EXP / "split.json"


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def stamp(value):
    return hashlib.sha256(encode(value)).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Content changed for {path.name}")


def save(path, value):
    blob = encode(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"Refusing to replace {path.name}")
        return
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("xb") as stream:
        stream.write(blob)
    temporary.replace(path)

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
WORK = BASE / "out/policy/sina"
PUBLIC = BASE / "experiments/policy/sina"
PLAN = PUBLIC / "protocol.json"
PLAN_SHA = "0251ed06818443f45216548a16daa36ad37b27392b9e3aaff435775264ecccc1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def checked(path, expected):
    raw = path.read_bytes()
    if path.is_symlink() or sha(raw) != expected:
        raise ValueError("P75 file digest mismatch")
    return raw


def committed(path):
    path = Path(path).absolute()
    ref = f"HEAD:{path.relative_to(BASE).as_posix()}"
    raw = subprocess.check_output(["git", "show", ref], cwd=BASE, stderr=subprocess.DEVNULL)
    if path.is_symlink() or path.read_bytes() != raw:
        raise ValueError("P75 requires committed inputs and source")
    return sha(raw)


def sources(*paths):
    if committed(PLAN) != PLAN_SHA:
        raise ValueError("P75 protocol changed")
    return {p.name: committed(p) for p in (Path(__file__), *map(Path, paths))}


def receipt(name):
    path = PUBLIC / name
    stamp = committed(path)
    record = json.loads(checked(path, stamp))
    if record.get("protocol_sha256") != PLAN_SHA:
        raise ValueError("P75 receipt protocol mismatch")
    return record, stamp


def store_once(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(pending, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != data:
                    raise ValueError("P75 cannot replace a different first artifact") from None
        finally:
            pending.unlink(missing_ok=True)
    return sha(data)


def publish(name, record):
    if "protocol_sha256" in record:
        raise ValueError("P75 reserved protocol field")
    return store_once(PUBLIC / name, encoded({"protocol_sha256": PLAN_SHA, **record}))

import hashlib
import json


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def cached(path, meta):
    marker = path.with_suffix(".json")
    if not marker.exists() or not path.exists():
        return False
    source = json.loads(marker.read_bytes())
    return source["inputs"] == meta and source["sha"] == digest(path)


def save(path, meta, data):
    import numpy as np

    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite acoustic feature")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, **data)
    temp.replace(path)
    temp.write_text(json.dumps({"inputs": meta, "sha": digest(path)}, sort_keys=True) + "\n")
    temp.replace(path.with_suffix(".json"))

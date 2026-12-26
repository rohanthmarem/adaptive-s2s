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


def continuation(directory, protocol):
    receipt = json.loads((directory / "complete.json").read_bytes())
    stamp = directory / "continuation.json"
    outputs = receipt["outputs"]
    if not receipt["job"] or outputs.get(stamp.name) != digest(stamp):
        raise ValueError("Unverified continuation")
    run = json.loads(stamp.read_bytes())
    allowed = json.loads(protocol.read_bytes())["continuation"]["runs"]
    if directory.name not in allowed or run["run"] != directory.name or run["design"] != digest(protocol):
        raise ValueError("Unmatched continuation")
    for name in ("pretrained.pt", "units.pt", "pretraining.json"):
        if outputs.get(name) != digest(directory / name):
            raise ValueError(f"Unexpected training artifact {name}")
    return outputs["pretrained.pt"]

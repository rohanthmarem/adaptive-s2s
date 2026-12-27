import json
from pathlib import Path

from scripts.v6_cache import digest
from scripts.v6_nv_storage import fetch

BASE = Path("experiments/speech_eq")
ROOT = Path("out/encoder_v6/speech_eq")
PLAN = BASE / "source.json"
SPEC = json.loads(PLAN.read_bytes())


def shards(*, download=False):
    for item in SPEC["files"]:
        remote = Path(item["path"])
        target = ROOT / remote.name
        if download:
            url = f"{SPEC['dataset']}/resolve/{SPEC['revision']}/{remote.parent}"
            fetch(url, target, {"bytes": item["bytes"], "sha": item["sha256"]})
        elif target.stat().st_size != item["bytes"] or digest(target) != item["sha256"]:
            raise ValueError("Unexpected SpeechEQ input")
        yield target


if __name__ == "__main__":
    for path in shards(download=True):
        print(path.name, path.stat().st_size, flush=True)

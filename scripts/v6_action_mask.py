import argparse
import json
import os
import re
import secrets

from scripts import v6_action_continuation as original
from scripts.v6_cache import digest

NAMES = tuple(
    f"{model}.{context}"
    for model in original.PLAN["generation"]
    for context in original.PLAN["contexts"]
)
COUNT = original.PLAN["stress_pairs"] * 2
MAX = original.PLAN["decoding"]["max_new_tokens"]


def allocation(study, root):
    folder = root / "private"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = folder / "allocation.json"
    if not key.exists():
        if (root / "semantic.json").exists():
            raise ValueError("Existing release cannot be remapped")
        labels = [secrets.token_hex(12) for _ in NAMES]
        secrets.SystemRandom().shuffle(labels)
        data = {"study": study, "map": dict(zip(labels, NAMES, strict=True))}
        with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
            json.dump(data, handle, sort_keys=True)
    state = json.loads(key.read_bytes())
    index = state["map"]
    if (
        state["study"] != study
        or sorted(index.values()) != sorted(NAMES)
        or not all(re.fullmatch("[a-f0-9]{24}", code) for code in index)
    ):
        raise ValueError("Incorrect arm mapping")
    return index


def release(study, keys, outputs, root):
    if (
        not re.fullmatch("[0-9a-f]{64}", study)
        or len(keys) != COUNT
        or len(set(keys)) != COUNT
        or set(outputs) != set(NAMES)
    ):
        raise ValueError("Changed action panel")
    for branch in outputs.values():
        if set(branch) != set(keys):
            raise ValueError("Incomplete branch")
        for row in branch.values():
            if (
                set(row) != {"text", "length", "truncated"}
                or not isinstance(row["text"], str)
                or not isinstance(row["truncated"], bool)
                or type(row["length"]) is not int
                or not 0 <= row["length"] <= MAX
            ):
                raise ValueError("Invalid action output")
    mapping = allocation(study, root)
    path = root / "semantic.json"
    data = {"study": study, "output": {k: outputs[v] for k, v in mapping.items()}}
    original.ps.write_json(path, data)
    return data, path


def export(study):
    ps = original.ps
    if study != ps.committed(original.RESULT):
        raise ValueError("Uncommitted or unfamiliar action results")
    source = ps.checked(original.RESULT, study)
    lock = original.run.LOCK
    if source["predictions"] != ps.committed(lock):
        raise ValueError("Prediction lock changed")
    sealed = ps.checked(lock, source["predictions"])
    record, outputs = original.readout(sealed["job"])
    if (
        record != sealed
        or source["references"] != ps.committed(original.data.DATA / "stress.references.jsonl")
        or source["promotion"] is not False
        or set(source["arms"]) != set(NAMES)
    ):
        raise ValueError("Action evaluation no longer matches its source")
    keys = record["manifest"]["panels"]["stress"]["ids"]
    _, path = release(study, keys, outputs, original.data.ROOT)
    return digest(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--study", required=True)
    print(export(cli.parse_args().study))

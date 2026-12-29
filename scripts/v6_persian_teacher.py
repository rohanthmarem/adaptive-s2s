from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_innovation_bank as bank
from scripts import v6_language_fit as fit
from scripts import v6_persian_pool as causal
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

data = causal.data
PLAN = data.PLAN.with_name("persian_probe_plan.json")
FEATURES = PLAN.with_name("persian_probe_inputs.json")
PRED = PLAN.with_name("persian_probe_predictions.json")
RESULT = PLAN.with_name("persian_probe_test.json")
ROOT = data.ROOT / "supervised"
CFG = json.loads(PLAN.read_bytes())
HERE = Path(__file__).resolve().relative_to(Path.cwd())


def protocol():
    cfg = committed(PLAN)
    arms = cfg["arms"]
    expected = causal.pool.PLAN["views"]
    if (
        cfg != CFG
        or any(digest(Path(f)) != value for f, value in cfg["pins"].items())
        or cfg["fit"]["recipe"] != fit.RECIPE
        or cfg["source"]["teacher"] != bank.language.data.SPEC["models"][bank.TEACHER]
        or cfg["source"]["usable"] != data.N
        or arms["gated"] != expected["gated"]
        or arms["raw"] != expected["raw"]
        or arms["mv_wide"] != causal.legacy.views.PLAN["views"]["wide"]
        or arms["joint"] != arms["mv_wide"] + arms["gated"][2:]
        or any(not fields or len(set(fields)) != len(fields) for fields in arms.values())
    ):
        raise ValueError("Changed pooled probe recipe")
    return cfg


def require_frozen():
    if not data.RESULT.is_file():
        raise ValueError("Freeze Persian listening transfer before supervised fitting")
    record = committed(data.RESULT)
    features = committed(data.SPEECH)
    predictions = committed(data.PRED)
    if (
        record["predictions"] != digest(data.PRED)
        or record["plan"] != digest(data.PLAN)
        or record["clips"] != data.N
        or record["speakers"] != 87
        or record["promote"] is not False
        or predictions["inputs"]["records"] != digest(data.SPEECH)
        or features["source"] != digest(data.MANIFEST)
        or features["rows"] != data.N
    ):
        raise ValueError("Frozen clip registry differs")


def validate(value, ticks):
    if ticks.ndim != 1 or ticks.dtype != np.int32 or not len(ticks) or ticks.min() < 1:
        raise ValueError("Invalid whole ticks")
    if set(value) != {"pooled", "frames"}:
        raise ValueError("Changed teacher outputs")
    x, frames = value["pooled"], value["frames"]
    if (
        frames.shape != ()
        or frames.dtype.kind not in "iu"
        or int(frames) != 4 * int(ticks.sum()) - len(ticks)
        or x.shape != (len(ticks), 1536)
        or x.dtype != np.float64
        or not np.isfinite(x).all()
        or np.any(x[:, 768:] < 0)
    ):
        raise ValueError("Incomplete teacher frames, means or deviations")


def reference(path, meta, ticks, factory=None):
    if path.is_symlink() or path.with_suffix(".json").is_symlink():
        raise ValueError("Redirected teacher checkpoint")
    block = causal.pool.audio.block
    prior = block(path, meta, factory is not None)
    if prior is None:
        values = factory()
        validate(values, ticks)
        save(path, meta, values)
        prior = block(path, meta, False)
        if any(not np.array_equal(v, prior[k]) for k, v in values.items()):
            raise ValueError("Teacher changed on reload")
    validate(prior, ticks)
    return prior["pooled"], digest(path)


MEMORY = PLAN.with_name("persian_teacher_memory.json")


class BatchTeacher:
    def __init__(self, model):
        self.model = model
        if (
            model.training
            or type(getattr(model, "alibi_biases", None)) is not dict
            or model.alibi_biases
        ):
            raise ValueError("Expected a fresh frozen emotion2vec teacher")

    def extract_features(self, x):
        try:
            return self.model.extract_features(x)
        finally:
            self.model.alibi_biases.clear()


def memory_protocol():
    spec = committed(MEMORY)
    location = Path("out/e2v_study/lib/funasr/models/emotion2vec")
    if (
        spec["parent"] != digest(PLAN)
        or spec["transfer"] != digest(data.RESULT)
        or spec["root"] != "teacher_per_batch"
        or len(spec["reference_blocks"]) != 3
        or any(spec["library"][key] != digest(location / key) for key in ("base.py", "model.py"))
    ):
        raise ValueError("Changed teacher inputs or attention implementation")
    return spec


def compare_original(path, meta, ticks, sha256, actual):
    prior, original = reference(path, meta, ticks)
    if (
        sha256 != original
        or prior.shape != actual.shape
        or prior.dtype != actual.dtype
        or prior.tobytes() != actual.tobytes()
    ):
        raise ValueError("Changing the attention cache changed the teacher moments")


def marker():
    teacher = digest(bank.language.TEACHER)
    if teacher != CFG["source"]["teacher"]:
        raise ValueError("Unexpected emotion2vec checkpoint")
    return {
        "code": sha(HERE),
        "plan": digest(PLAN),
        "previous": digest(data.RESULT),
        "audio": digest(data.MANIFEST),
        "causal": digest(data.SPEECH),
        "checkpoint": teacher,
        "configuration": digest(bank.language.TEACHER.with_name("config.yaml")),
    }


@torch.inference_mode()
def collect(deadline=None):
    protocol()
    require_frozen()
    if deadline is not None and any(p.exists() for p in (FEATURES, PRED, RESULT)):
        raise ValueError("Teacher features already sealed")
    parts, _, manifest = causal.source()
    meta = marker()
    spec = memory_protocol()
    model = None
    records = []
    chunks = []
    for j, row in enumerate(manifest["blocks"]):
        waves, ticks, _, checksum = data.block(parts, manifest["inputs"], j)
        causal.require_source(row, waves, ticks, checksum)
        path = ROOT / spec["root"] / f"{j:03d}.npz"
        info = meta | {"index": j, "record": row, "ticks": data.fingerprint(ticks)}
        if deadline is not None and not path.exists() and not path.with_suffix(".json").exists():
            if time.monotonic() >= deadline:
                print("Paused teacher", j, len(parts), flush=True)
                return None
            if model is None:
                model = BatchTeacher(bank.language.model_fn(bank.TEACHER))

        def build(x=waves, network=model):
            return bank.teacher(x, network)

        x, key = reference(
            path, info | {"bias": digest(MEMORY)}, ticks, build if deadline is not None else None
        )
        if j < len(spec["reference_blocks"]):
            compare_original(
                ROOT / "teacher" / path.name,
                info | {"code": spec["old_source"]},
                ticks,
                spec["reference_blocks"][j],
                x,
            )
        chunks.append(x)
        records.append(key)
        if model is not None:
            print("Teacher", j + 1, len(parts), flush=True)
    if len(set(records)) != len(parts) or sum(map(len, chunks)) != data.N or meta != marker():
        raise ValueError("Repeated block or changed source")
    return np.concatenate(chunks), {
        "inputs": meta,
        "blocks": records,
        "memory": digest(MEMORY),
        "bitwise_replay": spec["reference_blocks"],
        "frames": 4 * manifest["ticks"] - data.N,
    }


def views():
    reference_vectors, proof = collect()
    causal_groups, rows, receipt = causal.feature_set(True)
    if receipt != committed(data.SPEECH):
        raise ValueError("Frozen causal features changed")
    arrays = {"teacher": reference_vectors}
    for group in causal_groups.values():
        if arrays.keys() & group.keys():
            raise ValueError("Repeated source layer")
        arrays.update(group)
    used = {name for names in CFG["arms"].values() for name in names}
    if not used <= arrays.keys() or len(rows) != data.N:
        raise ValueError("Missing source layer")
    return arrays, rows, proof


def main(command, seconds):
    if command == "extract":
        if seconds < 1:
            raise ValueError("Specify a time budget")
        state = collect(time.monotonic() + seconds)
        if state is not None:
            print("Complete teacher", state[1]["frames"])
        return
    proof = views()[2]
    if command == "seal":
        write_once(FEATURES, proof)
    elif command != "verify" or committed(FEATURES) != proof:
        raise ValueError("Changed pooled moments")
    print(command, digest(FEATURES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["extract", "seal", "verify"])
    parser.add_argument("--seconds", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.command, args.seconds)

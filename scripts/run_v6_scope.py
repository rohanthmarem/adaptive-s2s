import argparse
import json
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np

from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_scope_gpu as job
from scripts import v6_scope_worlds as worlds
from scripts.run_v6_colab import verify_download
from scripts.v6_study_job import execute

DESIGN = ps.RESULTS / "scope_inference_plan.json"
TRAINER = Path("scripts/v6_scope_gpu.py")
RUNNER = Path("scripts/run_v6_scope.py")
SEAL = ps.RESULTS / "scope_readout.json"
INPUTS = ps.RESULTS / "scope_training_inputs.json"
ROOT = Path("out/encoder_v6/scope/language")


def spec():
    plan = ps.checked(DESIGN, ps.committed(DESIGN))
    if (
        any(ps.committed(Path(k)) != v for k, v in plan["pins"].items())
        or plan["word_plan"] != plan["pins"]["experiments/encoder_v6/scope_words_plan.json"]
        or plan["reader"] != plan["pins"]["scripts/v6_scope_source.py"]
    ):
        raise ValueError("Scope inputs changed")
    return plan


def assets():
    return {
        "plan.json": DESIGN,
        "inputs.json": INPUTS,
        "train.npz": ROOT / "train.npz",
        "dev.npz": ROOT / "dev.npz",
        "inkling_duplex/word_bridge.py": Path("src/inkling_duplex/word_bridge.py"),
        "inkling_duplex/reply_lora.py": Path("src/inkling_duplex/reply_lora.py"),
        TRAINER.name: TRAINER,
    }


def folder(key):
    if not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("Invalid run key")
    return ROOT / "t4" / key


def check_words(parts):
    vocab = {
        name: {w for row in rows for w in row} - {"only", "also", "didn't"}
        for name, rows in parts.items()
    }
    if set(vocab) != {"train", "dev"} or not all(vocab.values()) or vocab["train"] & vocab["dev"]:
        raise ValueError("Scenario vocabulary overlap")


def tokenizer(plan):
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids

    if qd.vocabulary_pins() != plan["tokenizer"]:
        raise ValueError("Unrecognized vocabulary")
    cfg = plan["frozen"]
    vocab = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    if (
        list(resolve_audio_token_ids(vocab)) != cfg["audio_start_pad_end"]
        or vocab.pad_token_id != cfg["pad"]
    ):
        raise ValueError("Unexpected special tokens")
    for name, choice in zip("ABC", cfg["choices"], strict=True):
        prefix = vocab.encode(cfg["finish"], add_special_tokens=False)
        if vocab.decode([choice]) != name or vocab.encode(
            cfg["finish"] + name, add_special_tokens=False
        ) != prefix + [choice]:
            raise ValueError("Unexpected suffix retokenization")
    return vocab


def prepare(write):
    plan = spec()
    vocab = tokenizer(plan)
    cfg = plan["frozen"]
    words = {}
    result = {"plan": ps.committed(DESIGN), "tokenizer": plan["tokenizer"], "splits": {}}
    ROOT.mkdir(parents=True, exist_ok=True)
    for part in ("train", "dev"):
        groups = worlds.examples(part)
        words[part] = [q.first + q.second for group in groups for q in group]
        data = worlds.pack(groups, vocab, cfg)
        n = plan["synthesis"][part]
        job.validate(data, n, cfg)
        path = assets()[f"{part}.npz"]
        if write and not INPUTS.exists() and not path.exists():
            with path.open("xb") as stream:
                np.savez_compressed(stream, **data)
        with np.load(path, allow_pickle=False) as archive:
            if set(data) != set(archive) or any(
                archive[k].dtype != a.dtype or not np.array_equal(archive[k], a)
                for k, a in data.items()
            ):
                raise ValueError("Stored scenarios changed")
        lengths = (data["ids"] != cfg["pad"]).sum(-1)
        result["splits"][part] = {
            "groups": n,
            "rows": int(lengths.size),
            "length": [int(lengths.min()), int(lengths.max())],
            "targets": np.bincount(data["labels"].ravel(), minlength=3).tolist(),
            "stress_sensitive_pairs": int(
                np.sum(data["labels"][:, ::2] != data["labels"][:, 1::2])
            ),
            "digest": ps.digest(path),
        }
    check_words(words)
    if write:
        ps.write_json(INPUTS, result)
    elif result != ps.checked(INPUTS, ps.committed(INPUTS)):
        raise ValueError("Changed synthetic inputs")
    print(result["splits"], flush=True)
    return result


def source(files):
    if files != assets() or set(files) != job.ALIASES:
        raise ValueError("Unexpected file upload")
    plan = spec()
    inputs = ps.checked(INPUTS, ps.committed(INPUTS))
    if (
        inputs["plan"] != ps.digest(DESIGN)
        or inputs["tokenizer"] != plan["tokenizer"]
        or any(
            ps.digest(files[f"{k}.npz"]) != inputs["splits"][k]["digest"] for k in ("train", "dev")
        )
    ):
        raise ValueError("Changed scenario manifest")
    return {
        "files": {name: ps.digest(p) for name, p in files.items()},
        "study": "scope",
        "trainer": ps.committed(TRAINER),
        "runner": ps.committed(RUNNER),
        "seed": plan["train"]["seed"],
    }


def check_fit(row, arm, plan):
    cfg = plan["train"]
    n = plan["synthesis"]["dev"] * plan["synthesis"]["queries_per_group"]
    curves = np.asarray([row["dev_loss"], row["train_loss"]], np.float64)
    counts = [row[k] for k in ("greedy_correct", "choice_correct", "invalid")]
    activity = row.get("activity", [])
    batches = plan["synthesis"]["train"] // cfg["batch_groups"]
    if (
        arm not in cfg["arms"]
        or curves.shape != (2, cfg["epochs"])
        or not np.isfinite(curves).all()
        or (curves < 0).any()
        or row["epoch"] != 1 + int(curves[0].argmin())
        or row["coverage"] != 96
        or len(activity) != cfg["epochs"]
        or any(
            type(entry.get("minimum")) is not int
            or type(entry.get("last")) is not int
            or not 1 <= entry["minimum"] <= batches
            or not 0 <= entry["last"] <= row["coverage"]
            or entry["minimum"] == batches
            and entry["last"] != row["coverage"]
            for entry in activity
        )
        or row["steps"] != cfg["epochs"] * plan["synthesis"]["train"] // cfg["batch_groups"]
        or not 0 <= row["reload_error"] <= 0.0001
        or any(type(x) is not int or not 0 <= x <= n for x in counts)
        or counts[0] > counts[1]
        or counts[0] + counts[2] > n
    ):
        raise ValueError("Invalid matched training receipt")


def outputs(key):
    plan = spec()
    root = folder(key)
    recorded = root / "source.json"
    if json.loads(recorded.read_bytes()) != source(assets()):
        raise ValueError("Unexpected training inputs")
    verify_download(root, key)
    record = json.loads((root / "complete.json").read_bytes())
    cfg = plan["train"]
    if (
        record["study"] != "scope"
        or record["source"] != ps.digest(recorded)
        or record["plan"] != ps.committed(DESIGN)
        or set(record["arms"]) != set(cfg["arms"])
        or record["transformers"] != plan["frozen"]["transformers"]
        or cfg["hardware"] not in record["device"].split()
        or not 0 < record["seconds"] < cfg["timeout"]
        or not 0 < record["peak_bytes"]
        or not set(record["outputs"]) == {f"{arm}.pt" for arm in cfg["arms"]}
    ):
        raise ValueError("Unexpected training environment")
    for arm, stats in record["arms"].items():
        check_fit(stats, arm, plan)
    return record


def sealed():
    result = ps.checked(SEAL, ps.committed(SEAL))
    if result != outputs(result["job"]):
        raise ValueError("Changed inference checkpoint")
    return folder(result["job"])


def launch(preview):
    if SEAL.exists() and not preview:
        raise ValueError("Scope checkpoints already sealed")
    plan = spec()
    prepare(False)
    files = assets()
    signature = source(files)
    key = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as base:
        stage = Path(base) / "upload"
        stage.mkdir()
        target = Path(base) / "preview" if preview else folder(key)
        cmd = remote.stage(
            stage,
            target,
            "scope",
            key,
            TRAINER,
            files,
            signature,
            plan["frozen"]["transformers"],
            plan["train"]["timeout"],
        )
        job.read(stage, ps.digest(target / "source.json"), "scope")
        print("verified", len(files), sum(p.stat().st_size for p in files.values()), flush=True)
        if preview:
            return
        print("study", "scope", key, flush=True)
        execute(cmd)
    print("verified", key, round(outputs(key)["seconds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for arg in ("prepare", "preview", "launch", "verify"):
        mode.add_argument("--" + arg, action="store_true")
    mode.add_argument("--freeze")
    args = parser.parse_args()
    if args.prepare:
        prepare(True)
    elif args.freeze:
        ps.write_json(SEAL, outputs(args.freeze))
        print(ps.digest(SEAL))
    elif args.verify:
        print(sealed(), ps.digest(SEAL))
    else:
        launch(args.preview)

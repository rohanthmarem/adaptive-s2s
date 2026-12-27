import argparse
import ast
import hashlib
import json
import tempfile
import uuid
from pathlib import Path

import numpy as np

from scripts import run_v6_attribute_transfer as transfer
from scripts import v6_study_job as remote
from scripts.v6_cache import digest

DESIGN = transfer.paths.DESIGN.with_name("nv_paper_plan.json")
SPEC = json.loads(DESIGN.read_bytes())
REPEAT = DESIGN.with_name("repeat_protocol.json")
ROOT = transfer.WORK.parent
RUNS = ROOT / "paper" / "supervised"
PROGRAM = "v6_paper_nv_gpu.py"


def export(temp, hashes=None):
    selected = {
        "v6_paper.py": ["Readout", "run_fold", "speaker_folds"],
        "v6_reference.py": ["score", "clip_folds"],
        "v6_paper_track.py": ["paired"],
    }
    pieces = [
        "import copy",
        "import numpy as np",
        "import torch",
        "from torch import nn",
        "from torch.nn import functional as F",
        "from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score",
    ]
    for key, names in selected.items():
        path = transfer.ROOT / "scripts" / key
        if digest(path) != (hashes or SPEC["shared"])[key]:
            raise ValueError("Changed readout source")
        code = path.read_text()
        tree = ast.parse(code)
        definitions = [
            ast.get_source_segment(code, x)
            for x in tree.body
            if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names
        ]
        if len(definitions) != len(names):
            raise ValueError("Missing readout definition")
        pieces.extend(definitions)
    target = temp / "paper_protocol.py"
    target.write_text("\n\n".join(pieces) + "\n")
    return target


def gather(parts, count):
    result = np.full(count, -1)
    for test, predicted in parts:
        if (
            predicted.shape != test.shape
            or len(np.unique(test)) != len(test)
            or not np.issubdtype(predicted.dtype, np.integer)
            or np.any((predicted < 0) | (predicted > 7))
            or np.any((test < 0) | (test >= count))
            or np.any(result[test] != -1)
        ):
            raise ValueError("Invalid evaluation fold")
        result[test] = predicted
    if np.any(result < 0):
        raise ValueError("Missing prediction")
    return result


def alignment(path, identity):
    with np.load(path) as z:
        names = z["ids"].tolist()
        if hashlib.sha256(json.dumps(names).encode()).hexdigest() != identity:
            raise ValueError("Inconsistent clip order")
        return z["labels"], z["actors"]


def pack(temp):
    base = Path("out/causal_prosody_v4/cache")
    meta = base / "affect_meta.json"
    source = base / "affect_x20_f16.npy"
    if digest(meta) != SPEC["metadata"] or digest(source) != SPEC["acoustic"]:
        raise ValueError("Unexpected speech inputs")
    raw = json.loads(meta.read_bytes())
    rows = [(i, r) for i, r in enumerate(raw) if r["corpus"] == "ravdess"]
    ids, actors, labels, lengths = map(
        np.array,
        zip(
            *[(r["id"], r["speaker"], r["label_idx"], r["n_ticks"]) for _, r in rows],
            strict=True,
        ),
    )
    indices = [i for i, _ in rows]
    if len(rows) != 1440 or len(np.unique(actors)) != 24:
        raise ValueError("Expected 1,440 speech trials across 24 actors")
    with np.load(ROOT / "paper" / "emotion2vec_base_100.npz") as ref:
        if not np.array_equal(labels, ref["labels"]) or not np.array_equal(
            ids, ref["ids"]
        ):
            raise ValueError("Changed readout membership")
    frames = np.load(source, mmap_mode="r")
    path = temp / "speech.npz"
    np.savez(
        path,
        ids=ids,
        actors=actors,
        labels=labels,
        lengths=lengths,
        x=frames[indices, : int(lengths.max()) * 4],
    )
    alignment(path, SPEC["identity"])
    return path


def prepare(folder, job):
    if (
        digest(REPEAT) != SPEC["repeat"]
        or digest(transfer.selection.RESULT) != SPEC["selection"]
    ):
        raise ValueError("Base evaluation or encoder selection changed")
    files = transfer.common_sources()
    features = next((ROOT / "paper").glob("emotion2vec_base_*.pt"))
    if digest(features) != SPEC["e2v"]:
        raise ValueError("Changed reference")
    files.update(
        {
            PROGRAM: transfer.ROOT / "scripts" / PROGRAM,
            "reference.pt": features,
            "speech.npz": pack(folder),
            "paper_protocol.py": export(folder),
            REPEAT.name: REPEAT,
            DESIGN.name: DESIGN,
        }
    )
    request = {
        "job": job,
        "driver": digest(Path(__file__)),
        "files": {k: digest(p) for k, p in files.items()},
    }
    return files, request


def check(target, request):
    receipt = json.loads((target / "complete.json").read_bytes())
    if (
        receipt["job"] != request["job"]
        or receipt["request"] != digest(target / "request.json")
        or request != json.loads((target / "request.json").read_bytes())
    ):
        raise ValueError("Invalid study receipt")
    required = set(SPEC["primary"] + SPEC["controls"])
    if receipt["device"] != "cuda" or set(receipt["outputs"]) != required:
        raise ValueError("Incomplete CUDA suite")
    repeat = json.loads(REPEAT.read_bytes())
    for name, expected in receipt["outputs"].items():
        path = target / f"{name}.json"
        if digest(path) != expected:
            raise ValueError("Changed prediction artifact")
        result = json.loads(path.read_bytes())
        if (
            result["arm"] != name
            or result["job"] != request["job"]
            or len(result["scores"])
            != len(SPEC["stages"]) * (1 + len(repeat["additional_fold_seeds"]))
        ):
            raise ValueError("Incomplete seed grid")
        for row in result["scores"]:
            gather(
                [(np.array(f["ids"]), np.array(f["pred"])) for f in row["folds"]], 1440
            )
    return receipt


def launch(folder, preview):
    job = uuid.uuid4().hex
    files, request = prepare(folder, job)
    path = folder / "preview" if preview else RUNS / job
    cmd = remote.assemble(
        folder,
        path,
        "readout",
        PROGRAM,
        files,
        request,
        timeout=6300,
        packages=["praat-parselmouth==0.4.7"],
    )
    print(
        "prepared",
        job,
        cmd.count("--upload"),
        round(sum(p.stat().st_size for p in files.values()) / 2**20, 1),
        flush=True,
    )
    if not preview:
        remote.execute(cmd)
        print("verified", job, len(check(path, request)["outputs"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    with tempfile.TemporaryDirectory() as root:
        launch(Path(root), parser.parse_args().preview)

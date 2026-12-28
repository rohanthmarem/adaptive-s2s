import argparse
import hashlib
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_exits as prior
from scripts import v6_exits_report as report
from scripts import v6_speaker_gpu as study
from scripts import v6_speaker_groups as ids
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

ROOT = prior.ROOT.with_name("speaker")
PLAN = prior.PLAN.with_name("speaker_plan.json")
LOCK = PLAN.with_name("speaker_dev.json")
DIAGNOSTIC = PLAN.with_name("speaker_match.json")
SPEC = json.loads(PLAN.read_bytes())
PROGRAM = "v6_speaker_gpu.py"


def check():
    prior.checked_plan()
    cfg = SPEC["base"]
    if (
        committed(PLAN) != SPEC
        or cfg["schedule"] != prior.TRAIN
        or cfg["seeds"] != prior.TRAIN["seeds"]
        or cfg["loss"] != prior.SPEC["loss"][cfg["exits"]]
        or cfg["parent"] != "wide"
        or cfg["exits"] != "shared"
        or SPEC["regimes"] != ["speaker", "permuted"]
    ):
        raise ValueError("Unexpected speaker study")
    for name, sha in SPEC["pins"].items():
        if digest(Path(name)) != sha:
            raise ValueError(f"Changed reference {name}")


def names():
    return [f"{mode}.{seed}" for mode, seed in study.trials(SPEC)]


def prepare(folder, job):
    check()
    files, manifest = prior.prepare(folder, job, "wide")
    with np.load(files["examples.npz"], allow_pickle=False) as inputs:
        bank = {key: inputs[key] for key in ("classes", "train", "y")}
    roster = ids.encode(*ids.inventory(prior.growth, bank))
    for mode, seed in study.trials(SPEC):
        study.assignment(roster, bank["classes"], bank["train"], mode, seed, SPEC["probe"])
    groups = folder / "identities.npy"
    np.save(groups, roster, allow_pickle=False)
    coverage = {str(code): int(roster[bank["classes"] == code].max()) + 1 for code in study.DOMAINS}
    files.update({groups.name: groups, PLAN.name: PLAN, PROGRAM: Path(study.__file__)})
    manifest["files"] = {k: digest(p) for k, p in files.items()}
    manifest["code"].update({str(p): digest(p) for p in [Path(__file__), Path(ids.__file__)]})
    manifest["speakers"] = coverage
    return files, manifest


def command(folder, target, files, manifest):
    cmd = prior.remote.assemble(folder, target, "speaker", PROGRAM, files, manifest, timeout=22500)
    start = cmd.index("--download")
    end = cmd.index("--download-on-fail")
    if cmd[start + 1 : end] != [f"/content/results:{target}"]:
        raise ValueError("Unexpected output path")
    outputs = ["receipt.json", *(name + s for name in names() for s in (".pt", ".npy"))]
    downloads = [
        value
        for key in outputs
        for value in ("--download", f"/content/results/{key}:{target}/{key}")
    ]
    return cmd[:start] + downloads + cmd[end:]


def launch(preview):
    job = uuid.uuid4().hex
    if not preview and LOCK.exists():
        raise ValueError("Existing frozen study")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        files, manifest = prepare(folder, job)
        target = folder / "preview" if preview else ROOT / job
        cmd = command(folder, target, files, manifest)
        print(
            job,
            cmd.count("--upload"),
            cmd.count("--download"),
            manifest["speakers"],
            manifest["counts"],
            flush=True,
        )
        if not preview:
            prior.remote.execute(cmd)


def validate_probe(record, roster, bank, seed, mode, baseline):
    shuffled = study.assignment(roster, bank["classes"], bank["train"], mode, seed, SPEC["probe"])
    expected = hashlib.sha256(shuffled.astype("<i8").tobytes()).hexdigest()
    if (
        record["assignment"] != expected
        or record["masks"] != baseline["masks"]
        or record["permutations"] != baseline["permutations"]
        or record["grid"][0]["probe"] is not None
    ):
        raise ValueError("Changed speaker assignment or acoustic schedule")
    for row in record["grid"][1:]:
        a, b, c = row["probe"]
        if (
            not all(math.isfinite(v) for v in (a, b, c))
            or a <= 0
            or b < -1e-6
            or c < 0
            or c > 1.0001
        ):
            raise ValueError("Invalid speaker loss")


def freeze(job):
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid identifier")
    root = ROOT / job
    trial = json.loads((root / "request.json").read_bytes())
    receipt = root / "receipt.json"
    result = json.loads(receipt.read_bytes())
    if (
        result["request"] != digest(root / "request.json")
        or result["job"] != job
        or set(result["runs"]) != set(names())
    ):
        raise ValueError("Missing conditions")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        _, rebuilt = prepare(folder, job)
        if trial != rebuilt:
            raise ValueError("Request drift")
        roster = np.load(folder / "identities.npy", allow_pickle=False)
    origin, baseline = report.sources("wide")
    bank = prior.growth.examples()[0]
    sample = study.listener.Examples(bank, "mixed", "cpu")
    verified = {}
    for mode, seed in study.trials(SPEC):
        name = f"{mode}.{seed}"
        control = f"wide.shared.{seed}"
        record = result["runs"][name]
        verify = baseline[control]
        validate_probe(record, roster, bank, seed, mode, verify)
        verified[name], initial = prior.verify_run(root, name, seed, sample, trial, record)
        logits = origin / (control + ".npy")
        if digest(logits) != verify["predictions"]:
            raise ValueError("Changed original logits")
        start = np.load(logits, allow_pickle=False)[0]
        np.testing.assert_allclose(
            initial,
            start,
            atol=SPEC["base"]["reference_initial_abs"],
            rtol=SPEC["base"]["reference_initial_rtol"],
        )
        verified[name]["initial_max_abs"] = float(np.abs(initial - start).max())
    write_once(LOCK, result | {"inputs": trial, "receipt": digest(receipt), "runs": verified})


def sources():
    check()
    record = committed(LOCK)
    job = record["job"]
    root = ROOT / job
    path = root / "request.json"
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or record["request"] != digest(path)
        or record["receipt"] != digest(root / "receipt.json")
        or record["inputs"] != json.loads(path.read_bytes())
        or set(record["runs"]) != set(names())
    ):
        raise ValueError("Invalid selected speaker models")
    for name, sha in record["inputs"]["code"].items():
        if digest(Path(name)) != sha:
            raise ValueError("Modified study code")
    if record["inputs"]["files"][PROGRAM] != digest(Path(study.__file__)):
        raise ValueError("Modified worker")
    return root, record["runs"]


@torch.inference_mode()
def representations(net, data):
    chunks = []
    size = prior.TRAIN["batch_size"]
    for offset in range(0, len(data.dev), size):
        rows = data.dev[offset : offset + size]
        chunks.append(net(*data.batch(rows))[2].numpy())
    return np.concatenate(chunks)


def diagnostic():
    root, runs = sources()
    original, controls = report.sources("wide")
    bank = prior.growth.examples()[0]
    sample = study.listener.Examples(bank, "mixed", "cpu")
    dev = ids.development(*ids.inventory(prior.growth, bank))
    labels = bank["y"][sample.dev]
    items = [(root, k, runs[k]) for k in names()]
    items.extend((original, k, v) for k, v in controls.items() if k.startswith("wide.shared."))
    results = {}
    for where, key, info in items:
        model, _ = report.load(where, key, info)
        features = representations(model, sample)
        results[key] = ids.match(features, labels, dev)
        del model
        print(key, results[key], flush=True)
    write_once(
        DIAGNOSTIC,
        {"results": results, "source": digest(LOCK), "plan": digest(PLAN), "n": len(labels)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--preview", action="store_true")
    cmd.add_argument("--launch", action="store_true")
    cmd.add_argument("--freeze")
    cmd.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        freeze(args.freeze)
    elif args.diagnostic:
        diagnostic()
    else:
        launch(args.preview)

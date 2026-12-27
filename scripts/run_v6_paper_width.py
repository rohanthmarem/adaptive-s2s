import argparse
import json
import math
import re
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np

from scripts import run_v6_paper_nv as ref
from scripts import v6_paper_nv_report as report
from scripts import v6_prosem as ps
from scripts.v6_cache import digest

DESIGN = ps.RESULTS / "paper_width_plan.json"
SPEC = json.loads(DESIGN.read_bytes())
PROGRAM = "v6_paper_width_gpu.py"
SEAL = DESIGN.with_name("paper_width_predictions.json")
RESULT = DESIGN.with_name("paper_width_test.json")


def folder(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Unexpected experiment name")
    return ref.ROOT / "paper" / "width" / job


def verified_protocol():
    for source, sha in SPEC["locks"].items():
        if ps.committed(Path(source)) != sha:
            raise ValueError("Changed evaluation dependency")
    reuse = SPEC["reuse"]
    if (
        ps.committed(ref.REPEAT.relative_to(ref.transfer.ROOT)) != reuse["protocol"]
        or ps.committed(ref.DESIGN.relative_to(ref.transfer.ROOT)) != reuse["plan"]
        or ref.SPEC["identity"] != reuse["clips"]
        or ref.SPEC["shared"] != reuse["programs"]
    ):
        raise ValueError("Mismatched readout protocol")
    return reuse["clips"]


def prepare(temp, job):
    folder(job)
    verified_protocol()
    files = {
        "streaming_affect.py": Path("src/adaptive_s2s/streaming_affect.py"),
        "v6_cache.py": Path("scripts/v6_cache.py"),
        PROGRAM: Path("scripts") / PROGRAM,
        "paper_protocol.py": ref.export(temp),
        "speech.npz": ref.pack(temp),
        DESIGN.name: DESIGN,
        ref.REPEAT.name: ref.REPEAT,
    }
    for name, info in SPEC["conditions"].items():
        path = ref.ROOT / "release" / name / "encoder.pt"
        if digest(path) != info["sha256"]:
            raise ValueError("Mismatched checkpoint")
        files[name + ".pt"] = path
    request = {
        "job": job,
        "plan": ps.committed(DESIGN),
        "launcher": ps.committed(Path("scripts/run_v6_paper_width.py")),
        "worker": ps.committed(files[PROGRAM]),
        "files": {k: digest(p) for k, p in files.items()},
    }
    return files, request


def launch(preview):
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        files, request = prepare(work, job)
        target = work / "preview" if preview else folder(job)
        args = ref.remote.assemble(work, target, "ravwide", PROGRAM, files, request, timeout=4500)
        print(job, len(files), sum(p.stat().st_size for p in files.values()), flush=True)
        if preview:
            import torch

            from scripts import v6_paper_width_gpu as gpu

            torch.set_num_threads(2)
            with np.load(files["speech.npz"], allow_pickle=False) as speech:
                raw = {key: speech[key][:10] for key in ("x", "lengths")}
                raw["x"] = raw["x"][:, : 4 * raw["lengths"].max()]
            for name, info in SPEC["conditions"].items():
                x, w = gpu.encode(files[name + ".pt"], raw, info, "cpu", 4)
                print(name, tuple(x.shape), float(w.sum()))
            return
        ref.remote.execute(args)


def attest(path, arm, job, expected, steps):
    row = ps.checked(path, expected)
    info = SPEC["conditions"][arm]
    if (
        row["job"] != job
        or row["arm"] != arm
        or row["encoder"] != info["sha256"]
        or row["width"] != info["width"]
        or row["steps"] != steps
        or len(row["scores"]) != 10
        or not 0 < row["elapsed"] < math.inf
    ):
        raise ValueError("Incorrect GPU panel")
    return row


def validate(temp, job):
    files, request = prepare(temp, job)
    root = folder(job)
    receipt = json.loads((root / "complete.json").read_bytes())
    if (
        receipt["job"] != job
        or set(receipt["outputs"]) != set(SPEC["compare"])
        or receipt["device"] != "cuda"
        or "T4" not in receipt["gpu"]
        or ps.checked(root / "request.json", receipt["request"]) != request
    ):
        raise ValueError("Mismatched execution")
    with np.load(files["speech.npz"], allow_pickle=False) as speech:
        steps = int(speech["lengths"].max())
    for arm, sha in receipt["outputs"].items():
        attest(root / f"{arm}.json", arm, job, sha, steps)
    archive = SPEC["archived"]
    for arm, sha in archive["files"].items():
        path = ref.RUNS / archive["job"] / f"{arm}.json"
        doc = ps.checked(path, sha)
        if doc["job"] != archive["job"] or doc["arm"] != arm:
            raise ValueError("Foreign reference result")
        shutil.copyfile(path, temp / path.name)
    return files, {"plan": request["plan"], "receipt": receipt, "archive": archive}


def passes(effect):
    limits = SPEC["threshold"]
    return (
        effect["delta_reference_wa"] >= limits["gain"]
        and effect["delta_reference_ci95"][0] > limits["lower_ci_above"]
    )


def score():
    stamp = ps.checked(SEAL, ps.committed(SEAL))
    job = stamp["receipt"]["job"]
    with tempfile.TemporaryDirectory() as d:
        temp = Path(d)
        files, verified = validate(temp, job)
        if verified != stamp:
            raise ValueError("Changed prediction lock")
        for key in SPEC["compare"]:
            shutil.copyfile(folder(job) / (key + ".json"), temp / (key + ".json"))
        labels, actors = ref.alignment(files["speech.npz"], SPEC["reuse"]["clips"])
        repeat = json.loads(ref.REPEAT.read_bytes())
        all_files = stamp["receipt"]["outputs"] | stamp["archive"]["files"]
        for key, sha in all_files.items():
            if digest(temp / f"{key}.json") != sha:
                raise ValueError("Panel changed while reading")
        stages = report.calculate(
            temp,
            {"outputs": all_files},
            files["paper_protocol.py"],
            labels,
            actors,
            SPEC["compare"],
            repeat["reference"],
            ["joint"],
            repeat,
        )
        old = json.loads(report.RESULT.read_bytes())
        for part, value in stages.items():
            for key in SPEC["archived"]["files"]:
                if value["models"][key] != old[part]["models"][key]:
                    raise ValueError("Old benchmark did not reproduce")
        effect = stages["speaker"]["comparisons"]["continued"]["all"]["wide"]
        ps.write_json(
            RESULT,
            dict(
                predictions=ps.committed(SEAL),
                published=SPEC["published"],
                passed=passes(effect),
                **stages,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--launch", action="store_true")
    task.add_argument("--preview", action="store_true")
    task.add_argument("--freeze")
    task.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        with tempfile.TemporaryDirectory() as folder_name:
            _, seal = validate(Path(folder_name), args.freeze)
            ps.write_json(SEAL, seal)
            print(seal["receipt"]["outputs"])
    elif args.score:
        score()
    else:
        launch(args.preview)

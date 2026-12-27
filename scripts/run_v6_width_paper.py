import argparse
import json
import re
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_paper_nv as paper
from scripts import v6_paper_nv_report as scoring
from scripts import v6_width_transfer as trial
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

PROGRAM = "v6_width_paper_gpu.py"
CONTROLS = ("joint", "emotion2vec_base", "frozen12")
ARMS = ("joint", "continued", "wide")
RUNS = paper.RUNS / "width"


def previous():
    design = trial.protocol()["secondary"]["ravdess"]
    if design["controls"] != list(CONTROLS) or design["difference"] != [
        "wide",
        "continued",
    ]:
        raise ValueError("Different frozen contrast")
    return json.loads(scoring.RESULT.read_bytes())


def prepare(folder, job):
    original = previous()["receipt"]
    models, runs, receipt = trial.selected()
    paths = {name: path for name, path in models.items() if not name.endswith(".npy")}
    paths.update({key + ".pt": runs / (key + ".pt") for key in ARMS[1:]})
    paths.update(
        {
            PROGRAM: Path(__file__).with_name(PROGRAM),
            paper.PROGRAM: Path(__file__).with_name(paper.PROGRAM),
            "speech.npz": paper.pack(folder),
            "paper_protocol.py": paper.export(folder),
            paper.REPEAT.name: paper.REPEAT,
        }
    )
    base = paper.RUNS / original["job"] / "request.json"
    if digest(base) != original["request"]:
        raise ValueError("Reference job has changed")
    existing = json.loads(base.read_bytes())["files"]
    hashes = {k: digest(v) for k, v in paths.items()}
    for name in existing.keys() & hashes.keys():
        if hashes[name] != existing[name]:
            raise ValueError("Changed paper controls or inputs")
    request = {
        "job": job,
        "driver": digest(Path(__file__)),
        "files": hashes,
        "gpu": original["gpu"],
        "torch": original["torch"],
        "arms": list(ARMS),
        "transfers": digest(trial.DESIGN),
        "selection": digest(trial.report.LOCK),
        "training": receipt["job"],
    }
    return paths, request


def verified(directory, receipt, arm):
    path = directory / (arm + ".json")
    if digest(path) != receipt["outputs"][arm]:
        raise ValueError("Prediction artifact changed")
    doc = json.loads(path.read_bytes())
    if (
        doc["arm"] != arm
        or doc["job"] != receipt["job"]
        or doc["width"] != (768 if arm in ("wide", "emotion2vec_base") else 384)
    ):
        raise ValueError("Incorrect width or study arm")
    return path, doc


def join(out, original, latest):
    older, previous_receipt = original
    newer, receipt = latest
    if (
        set(receipt["outputs"]) != set(ARMS)
        or not set(CONTROLS) <= previous_receipt["outputs"].keys()
        or receipt["device"] != "cuda"
        or any(receipt[k] != previous_receipt[k] for k in ("device", "gpu", "torch"))
    ):
        raise ValueError("Missing or unmatched GPU controls")
    rows = {arm: verified(older, previous_receipt, arm) for arm in CONTROLS}
    extra = {arm: verified(newer, receipt, arm) for arm in ARMS}
    if rows["joint"][1]["scores"] != extra["joint"][1]["scores"] or any(
        doc["steps"] != rows["joint"][1]["steps"] for _, doc in extra.values()
    ):
        raise ValueError("Reference repeat predictions drifted")
    out.mkdir()
    sources = {}
    for name, (path, _) in (rows | extra).items():
        (out / path.name).symlink_to(path.resolve())
        sources[name] = digest(path)
    return {"outputs": sources}


def replicated(old, new):
    for stage in ("clip", "speaker"):
        for name in CONTROLS:
            if old[stage]["models"][name] != new[stage]["models"][name]:
                raise ValueError("Unexpected prior control reproduction")


def score(folder, job):
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Unknown paper run")
    files, request = prepare(folder, job)
    root = RUNS / job
    receipt = json.loads((root / "complete.json").read_bytes())
    if (
        receipt["job"] != job
        or receipt["request"] != digest(root / "request.json")
        or json.loads((root / "request.json").read_bytes()) != request
    ):
        raise ValueError("Study inputs or receipt have changed")
    prior = previous()
    control = prior["receipt"]
    merged = folder / "combined"
    table = join(merged, (paper.RUNS / control["job"], control), (root, receipt))
    labels, actors = paper.alignment(files["speech.npz"], paper.SPEC["identity"])
    stages = scoring.calculate(
        merged,
        table,
        files["paper_protocol.py"],
        labels,
        actors,
        ["wide", "continued"],
        "emotion2vec_base",
        CONTROLS,
        json.loads(paper.REPEAT.read_bytes()),
    )
    replicated(prior, stages)
    report = {
        "protocol": digest(trial.DESIGN),
        "reference": digest(scoring.RESULT),
        "selection": digest(trial.report.LOCK),
        "receipt": receipt,
        "controls": list(CONTROLS),
        "replayed_joint": True,
        "published": prior["published"],
        "clips": len(labels),
        "actors": 24,
        "draws": prior["draws"],
        "exploratory": True,
        "live_default": False,
        **stages,
    }
    write_once(trial.DESIGN.with_name("width_paper.json"), report)


def launch(folder, preview):
    job = uuid.uuid4().hex
    paths, request = prepare(folder, job)
    target = folder / "staging" if preview else RUNS / job
    cmd = paper.remote.assemble(
        folder,
        target,
        "widthpaper",
        PROGRAM,
        paths,
        request,
        timeout=5400,
        packages=["praat-parselmouth==0.4.7"],
    )
    print("prepared", job, cmd.count("--upload"), flush=True)
    if not preview:
        paper.remote.execute(cmd)
        score(folder, job)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--score")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        if args.score:
            score(Path(work), args.score)
        else:
            launch(Path(work), args.preview)

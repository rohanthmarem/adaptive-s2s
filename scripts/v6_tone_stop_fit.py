import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/v6_tone_stop_fit.py")
CORE = Path("src/inkling_duplex/tone_stop.py")
PLAN = Path("experiments/encoder_v6/tone_stop_plan.json")
BANK = PLAN.with_name("tone_stop_bank.json")
RESULT = PLAN.with_name("tone_stop_fit.json")
WORK = Path("out/encoder_v6/tone/stop_fit")
SHAPE = (271, 4, 229)
TOTAL = 122203
ARMS = ("constant", "log_position", "hidden", "shuffled")


def encode(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def folder(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Bad run key")
    path = WORK / job
    if path.is_symlink():
        raise ValueError("Unexpected run link")
    return path


def lengths(targets):
    import numpy as np

    if targets.ndim != 3 or targets.shape[1] != 4 or targets.dtype != np.int64:
        raise ValueError("Need four signed int64 targets")
    n = (targets != -1).sum(-1)
    pos = np.arange(targets.shape[-1])
    before = pos < n[..., None] - 1
    final = pos == n[..., None] - 1
    if (
        (n < 2).any()
        or (targets[before] < 0).any()
        or (targets[before] >= 248044).any()
        or (targets[final] != 248046).any()
        or (targets[~(before | final)] != -1).any()
    ):
        raise ValueError("Malformed stopped answer")
    return n.tolist()


def join(values, proof):
    import numpy as np

    queries, classes, groups = SHAPE
    components = proof["components"]
    if (
        len(components) != queries
        or any(type(n) is not int or n < 0 for n in components)
        or len(set(components)) != groups
        or values["lengths"].dtype != np.int64
        or values["lengths"].shape != (queries, classes)
        or encode(values["lengths"].tolist()) != encode(proof["lengths"])
    ):
        raise ValueError("Changed training alignment")
    return np.asarray(components, np.int64)


def bind():
    import numpy as np

    from scripts import run_v6_tone_stop_bank as bank
    from scripts import v6_prosem as ps
    from scripts import v6_tone_data as data

    pins = {
        str(k): ps.committed(k)
        for k in (HERE, CORE, PLAN, BANK, bank.HERE, bank.TRANSPORT, data.INPUTS)
    }
    receipt = json.loads(BANK.read_bytes())
    record = bank.outputs(receipt["job"])
    plan = json.loads(PLAN.read_bytes())
    train = plan["training"]
    info = data.frozen()
    if (
        receipt != record
        or not record["audit"]["passed"]
        or info["files"]["train"]["sha"] != train["train_sha256"]
        or record["context_sha"] != train["context_sha256"]
        or record["model_sha"] != train["model_sha256"]
        or info["stops"] != [248046, 248044]
        or info["cap"] != 192
        or info["clusters"]["shared"] != 0
        or plan["objective"]["arms"] != list(ARMS)
        or plan["scope"] != "training_screen_only"
    ):
        raise ValueError("Wrong frozen readout, training population or procedure")
    before = data.source.prepare(data.source.training_rows())
    if before.metrics != data.census.source_info()["census"] or len(before.train) != SHAPE[0]:
        raise ValueError("Original pre-token split no longer matches every packed training row")
    groups = data.clusters(
        *data.source.index_records(data.source.training_rows()), [g.query for g in before.train]
    )
    with np.load(data.path("train"), allow_pickle=False) as z:
        table = lengths(z["targets"])
    if sum(map(sum, table)) != TOTAL:
        raise ValueError("Missing training tokens")
    path = bank.folder(receipt["job"]) / "bank.npz"
    proof = {
        "pins": pins,
        "core": pins[str(CORE)],
        "bank": record["outputs"]["bank.npz"],
        "components": groups.tolist(),
        "lengths": table,
    }
    with np.load(path, allow_pickle=False) as archive:
        join(archive, proof)
    return proof, path


def command(root, job, key, bank):
    return [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--session",
        "stopfit-" + job[:8],
        "--upload",
        f"{root / 'binding.json'}:/content/binding.json",
        "--upload",
        f"{CORE}:/content/tone_stop.py",
        "--upload",
        f"{bank}:/content/bank.npz",
        "--download",
        f"/content/results:{root / 'results'}",
        "--download-on-fail",
        "--timeout",
        "2400",
        str(HERE),
        "--",
        "--compute",
        key,
    ]


def launch(preview):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    payload, bank = bind()
    with tempfile.TemporaryDirectory() as scratch:
        job = uuid.uuid4().hex
        root = Path(scratch) / job if preview else folder(job)
        root.mkdir(mode=0o700, parents=True)
        marker = root / "binding.json"
        marker.write_bytes(encode(payload))
        key = sha(marker)
        cmd = command(root, job, key, bank)
        print("stop_fit", job, key, len(payload["components"]), bank.stat().st_size, flush=True)
        if not preview:
            os.execvpe(
                cmd[0],
                cmd,
                os.environ
                | {
                    "PYTHONUNBUFFERED": "1",
                    "COLAB_CLI_REQUEST_TIMEOUT": "120",
                    "COLAB_CLI_ASSIGN_RETRIES": "0",
                },
            )


def verify_inputs(root, key):
    marker = root / "binding.json"
    if sha(marker) != key:
        raise ValueError("Changed proof")
    proof = json.loads(marker.read_bytes())
    if sha(root / "tone_stop.py") != proof["core"] or sha(root / "bank.npz") != proof["bank"]:
        raise ValueError("Training bytes changed")
    return proof


def solve(bank, components):
    import tone_stop

    return tone_stop.fit(bank, components)


def replicate(bank, components):
    first = solve(bank, components)
    if encode(first) != encode(solve(bank, components)):
        raise ValueError("Fit replay mismatch")
    return first


def compute(key):
    import resource

    root = Path("/content")
    proof = verify_inputs(root, key)
    output = root / "results"
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Nonempty output directory")
    os.environ.update(
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""
    )
    sys.path.insert(0, str(root))
    import numpy as np
    import scipy
    import tone_stop

    if Path(tone_stop.__file__).resolve() != root / "tone_stop.py":
        raise ValueError("Wrong stop implementation")
    with np.load(root / "bank.npz", allow_pickle=False) as z:
        values = dict(z)
    groups = join(values, proof)
    begin = time.monotonic()
    heads, audit = replicate(values, groups)
    duration = time.monotonic() - begin
    path = output / "heads.json"
    path.write_bytes(encode(heads))
    record = {
        "binding": key,
        "audit": audit,
        "heads": sha(path),
        "runs": 2,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "seconds": duration,
        "peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    (output / "complete.json").write_bytes(encode(record))
    print("fit", duration, record["peak_bytes"], audit["passed"], flush=True)


def validate(heads, record):
    audit = record["audit"]
    checks = audit["checks"]
    if (
        record["runs"] != 2
        or not 0 < record["seconds"] <= 2400
        or not 0 < record["peak_bytes"] <= 7 * 2**30
        or set(heads) != set(ARMS)
        or set(audit["arms"]) != set(ARMS)
        or (audit["queries"], audit["answers"], audit["tokens"], audit["components"])
        != (271, 1084, TOTAL, 229)
        or sum(audit["fold_queries"]) != 271
        or len(audit["fold_queries"]) != 4
        or min(audit["fold_queries"]) < 1
        or set(checks)
        != {"beats_native", "beats_controls", "fold_wins", "oof_admissible", "refit_admissible"}
        or audit["passed"] is not all(checks.values())
    ):
        raise ValueError("Incomplete stop model replay")
    for name, width in zip(ARMS, (0, 1, 1024, 1024), strict=True):
        spec = heads[name]
        details = audit["arms"][name]
        chosen = details["selected"]
        cv = details["cv"]
        if (
            spec["arm"] != name
            or len(spec["weight"]) != width
            or spec["ridge"] != cv["ridge"]
            or spec["offset"] != (None if chosen is None else chosen["offset"])
            or not all(math.isfinite(x) for x in [*spec["weight"], spec["bias"]])
            or len(details["offsets"]) != 33
            or len(cv["fits"]) != 4
            or any(f["gradient_inf"] > 0.005 for f in [details["refit"], *cv["fits"]])
            or details["refit"]["tokens"] != TOTAL
            or cv not in details["candidates"]
            or cv != min(details["candidates"], key=lambda x: (x["nll"], -x["ridge"]))
            or chosen
            != min(
                (x for x in details["offsets"] if x["admissible"]),
                key=lambda x: (-x["net"], -x["rescues"], x["shifted_nll_change"], x["offset"]),
                default=None,
            )
        ):
            raise ValueError("Inconsistent fit, model selection or replay")


def results(job):
    proof, _ = bind()
    root = folder(job)
    path = root / "results"
    marker = root / "binding.json"
    if (
        marker.is_symlink()
        or marker.read_bytes() != encode(proof)
        or path.is_symlink()
        or {p.name for p in path.iterdir()} != {"heads.json", "complete.json"}
    ):
        raise ValueError("Unexpected local study folder or altered inputs")
    core = path / "heads.json"
    finish = path / "complete.json"
    if (
        finish.is_symlink()
        or finish.stat().st_size > 2**21
        or core.is_symlink()
        or core.stat().st_size > 2**20
    ):
        raise ValueError("Unexpected result file")
    record = json.loads(finish.read_bytes())
    heads = json.loads(core.read_bytes())
    if (
        record["binding"] != sha(marker)
        or record["heads"] != sha(core)
        or core.read_bytes() != encode(heads)
        or finish.read_bytes() != encode(record)
    ):
        raise ValueError("Modified stop fitting outputs")
    validate(heads, record)
    return heads, {
        "job": job,
        "bank": proof["bank"],
        "pins": proof["pins"],
        "proof": sha(finish),
        **record,
    }


def frozen():
    from scripts import v6_prosem as ps

    ps.committed(RESULT)
    expected = json.loads(RESULT.read_bytes())
    heads, record = results(expected["job"])
    if encode(record) != encode(expected):
        raise ValueError("Changed fit receipt")
    return heads, record


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    group.add_argument("--compute")
    group.add_argument("--freeze")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.preview or args.launch:
        return launch(args.preview)
    if args.compute:
        return compute(args.compute)
    if args.freeze:
        from scripts import v6_prosem as ps

        _, record = results(args.freeze)
        ps.write_json(RESULT, record)
    else:
        _, record = frozen()
    print(record["job"], record["audit"]["checks"], flush=True)


if __name__ == "__main__":
    main()

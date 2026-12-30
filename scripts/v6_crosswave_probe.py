from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import resource
import signal
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from zipfile import ZipFile, ZipInfo

THREADS = (
    "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)

if __name__ == "__main__":
    for key in THREADS:
        os.environ[key] = "1"

import numpy as np

from scripts import v6_crosswave_probe_bind as bind
from scripts.v6_crosswave_probe_bind import CFG, PRED, REPLAY, RESULT, ROOT, data, prior
from scripts.v6_prosem import committed as pin

BUILT = set()
SEALS = (PRED, REPLAY, RESULT)
STAGES = ("preflight", "inputs", "fit", "seal", "verify", "replay", "score")


@dataclass(frozen=True)
class Job:
    mode: str
    arm: str
    number: int
    fold: tuple[np.ndarray, ...]

    @property
    def file(self):
        return ROOT / f"{self.mode}-{self.arm}-{self.number:02d}.npz"

    def signature(self, inputs):
        record = {
            "inputs": inputs, "mode": self.mode, "arm": self.arm, "number": self.number,
            "indices": list(map(data.fingerprint, self.fold)),
        }
        return hashlib.sha256(encode(record)).hexdigest()


def jobs(rows):
    tasks = []
    for mode, protocol in CFG["protocols"].items():
        folds = prior.probe.folds(rows, mode)
        tested = np.concatenate([fold[2] for fold in folds])
        if (
            len(folds) != protocol["n"]
            or len(np.unique(tested)) != len(tested)
            or (mode != "provided" and len(tested) != len(rows))
        ):
            raise ValueError("Incomplete out-of-fold coverage")
        for number, fold in enumerate(folds):
            if (
                len(fold) != 3
                or not np.array_equal(np.sort(np.concatenate(fold)), np.arange(len(rows)))
                or any(
                    j.dtype != np.int64 or j.ndim != 1 or not len(j) or np.any(np.diff(j) <= 0)
                    for j in fold
                )
            ):
                raise ValueError("Each row needs one role in the original order")
            if mode != "clip":
                speakers = [{rows[i].speaker for i in ids} for ids in fold]
                if sum(map(len, speakers)) != len(set.union(*speakers)):
                    raise ValueError("A speaker appears in multiple roles")
            tasks.extend(Job(mode, arm, number, fold) for arm in CFG["arms"])
    if len(tasks) != 63 or len({j.file for j in tasks}) != len(tasks):
        raise ValueError("Expected all 63 P67 jobs")
    return tasks


def estimate(arrays, rows, job):
    train, valid, _ = job.fold
    targets = np.full(len(rows), -1, np.int64)
    for i in np.concatenate((train, valid)):
        targets[i] = data.AXES.index(rows[i].label)
    x = prior.probe.project(arrays, CFG["arms"][job.arm], train)
    if x.shape != (len(rows), CFG["preprocess"]["rank"]) or x.dtype != np.float32:
        raise ValueError("Unexpected training projection")
    projection = data.fingerprint(x)
    values = prior.fit_all(x, targets, job.fold)
    prior.validate(values, job.fold)
    return values, projection


def encode(record):
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def pack(values, signature, projection):
    arrays = values | {
        "signature": np.frombuffer(bytes.fromhex(signature), np.uint8),
        "projection": np.frombuffer(bytes.fromhex(projection), np.uint8),
    }
    checksum = bind.direct.audio.pool.fingerprint(arrays)
    arrays["checksum"] = np.frombuffer(bytes.fromhex(checksum), np.uint8)
    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        for name in sorted(arrays):
            with archive.open(ZipInfo(name + ".npy"), "w") as stream:
                np.lib.format.write_array(stream, arrays[name], version=(1, 0), allow_pickle=False)
    return payload.getvalue()


def unpack(payload, signature, fold):
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        names = {"signature", "projection", "checksum", "selection", "test", "prob"}
        if len(archive.files) != len(names) or set(archive.files) != names:
            raise ValueError("Unexpected private fold fields")
        values = dict(archive)
    for name in ("signature", "projection", "checksum"):
        if values[name].shape != (32,) or values[name].dtype != np.uint8:
            raise ValueError("Invalid fold digest")
    if values.pop("signature").tobytes().hex() != signature:
        raise ValueError("Wrong protocol, inputs or fold order")
    projection = values.pop("projection").tobytes().hex()
    values.pop("checksum")
    prior.validate(values, fold)
    if payload != pack(values, signature, projection):
        raise ValueError("Changed private forecast bytes")
    return values, projection


def publish(path, payload):
    if path.absolute() != path.resolve():
        raise ValueError("Redirected destination")
    with tempfile.NamedTemporaryFile(dir=path.parent.parent) as staged:
        staged.write(payload)
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, path)
    if path.read_bytes() != payload:
        raise ValueError("Stored payload differs")


def usage():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def check_memory():
    if usage() > 2560:
        raise MemoryError("P67 exceeded 2560 MiB peak RSS")


class Paused(BaseException):
    pass


@contextmanager
def budget(seconds):
    if seconds is None:
        yield
        return
    if type(seconds) is not int or seconds < 1 or signal.getitimer(signal.ITIMER_REAL)[0]:
        raise ValueError("Expected an exclusive positive fitting budget")

    def pause(*_):
        raise Paused("P67 fit paused at its time budget")

    previous = signal.signal(signal.SIGALRM, pause)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def inventory(tasks, build):
    if ROOT.resolve() != ROOT.absolute():
        raise ValueError("Redirected fold directory")
    if build and not ROOT.exists():
        ROOT.mkdir(mode=0o700, parents=True)
    if not ROOT.is_dir() or ROOT.stat().st_mode & 0o077:
        raise ValueError("Expected the private P67 directory")
    found = set(ROOT.iterdir())
    if (
        found != {j.file for j in tasks[:len(found)]}
        or any(
            p.is_symlink() or not p.is_file() or p.stat().st_mode & 0o077
            or p.stat().st_nlink != 1 or p.stat().st_size > 512 * 1024
            for p in found
        )
        or (not build and len(found) != len(tasks))
    ):
        raise ValueError("Expected a complete, contiguous private forecast prefix")
    return len(found)


def collect(tasks, arrays, rows, inputs, build):
    start = monotonic()
    existing = inventory(tasks, build)
    held = {mode: {a: [] for a in CFG["arms"]} for mode in CFG["protocols"]}
    trials = []
    for i, job in enumerate(tasks):
        signature = job.signature(inputs)
        if i >= existing:
            if any(p.exists() for p in SEALS):
                raise ValueError("Predictions were already frozen")
            values, projection = estimate(arrays, rows, job)
            check_memory()
            raw = pack(values, signature, projection)
            BUILT.add(ROOT)
            publish(job.file, raw)
            print("saved", i + 1, job.file.stem, round(monotonic() - start, 2), flush=True)
        payload = job.file.read_bytes()
        values, projection = unpack(payload, signature, job.fold)
        held[job.mode][job.arm].append(values)
        trials.append({
            "job": job.file.stem, "sha": hashlib.sha256(payload).hexdigest(),
            "projection": projection, "roles": list(map(len, job.fold)),
            "selection": values["selection"].tolist(),
        })
    inventory(tasks, False)
    return held, {
        "inputs": inputs, "folds": len(tasks), "fits": len(tasks) * len(prior.SEEDS),
        "trials": trials,
    }


def replay(tasks, report, arrays=None, rows=None):
    verified = {}
    for job, trial in zip(tasks, report["trials"], strict=True):
        if job.number != 0:
            continue
        if arrays is not None:
            values, projection = estimate(arrays, rows, job)
            check_memory()
            payload = pack(values, job.signature(report["inputs"]), projection)
            if (
                trial["projection"] != projection
                or hashlib.sha256(payload).hexdigest() != trial["sha"]
                or payload != job.file.read_bytes()
            ):
                raise ValueError("First fold did not reproduce byte for byte")
            print("reproduced", job.file.stem, flush=True)
        verified[job.file.stem] = trial["sha"]
    if len(verified) != 9:
        raise ValueError("Require every protocol by representation combination")
    return {
        "predictions": pin(PRED), "folds": len(verified),
        "fits": len(verified) * len(prior.SEEDS), "reproduced": verified,
    }


def state(stage):
    present = tuple(path for path in SEALS if path.exists())
    if any(path.is_symlink() for path in SEALS) or present != SEALS[:len(present)]:
        raise ValueError("Invalid receipt chain")
    required = {"fit": 0, "seal": 0, "replay": 1, "score": 2}
    if stage in required and required[stage] != len(present):
        raise ValueError("Wrong stage for the frozen P67 receipts")
    if stage != "fit" and ROOT in BUILT:
        raise ValueError("Use a fresh process after fitting")
    return {path: pin(path) for path in present}


def finalize(stage, inputs, seals, path, record):
    check_memory()
    if (
        state(stage) != seals
        or bind.release() != inputs["direct"]
        or bind.code() != inputs["implementation"]
    ):
        raise ValueError("Receipt or source changed during the stage")
    payload = encode(record)
    if path in seals:
        if path.read_bytes() != payload:
            raise ValueError(f"Changed P67 aggregate {path.name}")
    else:
        publish(path, payload)
    print(stage, path.name, hashlib.sha256(payload).hexdigest(), flush=True)


def run(stage):
    if stage not in STAGES:
        raise ValueError("Unknown P67 stage")
    if stage == "preflight":
        print(bind.PLAN_SHA, bind.code(), flush=True)
        return
    seals = state(stage)
    arrays, rows, inputs = bind.prepare(score=stage == "score" or RESULT in seals)
    tasks = jobs(rows)
    check_memory()
    if stage == "inputs":
        print("matched", len(rows), len(tasks), inputs["direct"], flush=True)
        return
    held, report = collect(tasks, arrays, rows, inputs, stage == "fit")
    if stage == "fit":
        print("complete", report["fits"], flush=True)
        return
    if PRED not in seals:
        if stage == "seal":
            finalize(stage, inputs, seals, PRED, report)
        else:
            print("verified", report["fits"], "unsealed", flush=True)
        return
    if PRED.read_bytes() != encode(report):
        raise ValueError("Private forecasts do not match the committed selection")
    if stage == "replay":
        finalize(stage, inputs, seals, REPLAY, replay(tasks, report, arrays, rows))
        return
    if REPLAY in seals and REPLAY.read_bytes() != encode(replay(tasks, report)):
        raise ValueError("Changed first-fold replay proof")
    if stage == "score" or RESULT in seals:
        del arrays
        from scripts.v6_crosswave_probe_score import score

        finalize(stage, inputs, seals, RESULT, score(rows, held, inputs, seals))
    else:
        print("verified", report["fits"], len(seals), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    if args.stage == "fit":
        if not args.seconds or args.seconds <= 0:
            parser.error("fit requires a positive --seconds budget")
    elif args.seconds is not None:
        parser.error("only fit accepts --seconds")
    start = monotonic()
    try:
        with budget(args.seconds):
            bind.direct.runtime()
            run(args.stage)
            check_memory()
    except Paused:
        print("paused", flush=True)
    finally:
        print("seconds", round(monotonic() - start, 2), "peak_MiB", round(usage(), 1), flush=True)


if __name__ == "__main__":
    main()

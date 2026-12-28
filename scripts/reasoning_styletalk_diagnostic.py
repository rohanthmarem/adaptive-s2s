from __future__ import annotations

import argparse
import fcntl
import os
import re
import resource
import signal
import subprocess
import sys
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.reasoning_direct_store import ROOT, file_hash, read, require, save, timestamp
from scripts.reasoning_styletalk_release import git_blob
from scripts.reasoning_styletalk_stage import Guard, code, window

from scripts.reasoning_styletalk_fit_stage import verified as prior_verified

PLAN = ROOT / "experiments/reasoning/styletalk/solver_diagnostic_plan.json"
LOCK = PLAN.with_name("solver_diagnostic_lock.json")
WORK = ROOT / "out/reasoning/styletalk/solver_diagnostic"


def verified(pin):
    require(file_hash(LOCK) == pin, "lock")
    lock = read(LOCK)
    require(file_hash(PLAN) == lock["plan_sha256"], "plan")
    require(git_blob(Path(__file__).read_bytes()) == lock["script"], "script")
    config = read(PLAN)
    require(file_hash(PLAN.with_name("fit_failure.json")) == config["failure_sha256"], "failure")
    prior, source = prior_verified(config["prior_lock_sha256"])
    require(source["test_count"] == 21, "test_count")
    return config, prior


def diagnose(config):
    from unittest.mock import patch

    import numpy as np
    import scipy
    from scripts import reasoning_styletalk_model as model
    from scripts.reasoning_styletalk_fit import load_inputs, partitions, train

    cohort, signals = load_inputs(config)
    items, _ = next(partitions(cohort.items))
    heads = ("p", "t", *model.BLOCKS[:-1], model.ROTATED, "wide")
    original = model.minimize
    calls = []

    def probe(fun, initial, **kwargs):
        require(kwargs == dict(jac=True, method="L-BFGS-B", options=model.SOLVER), "solver_drift")
        j, k = divmod(len(calls), 3)
        _, gradient = fun(initial)
        size = float(np.linalg.norm(gradient))
        direction = gradient / max(size, 1e-12)
        step = .0001 * direction
        numeric = float((fun(initial + step)[0] - fun(initial - step)[0]) / .0002)
        result = original(fun, initial, **kwargs)
        finite = dict(x=bool(np.isfinite(result.x).all()), objective=bool(np.isfinite(result.fun)),
                      gradient=bool(np.isfinite(result.jac).all()))
        message = str(result.message).upper()
        terms = ("ABNORMAL", "ITERATION", "EVALUATION", "CONVERGENCE", "LINE SEARCH", "ROUNDING")
        calls.append(dict(head=heads[j], axis=model.NAMES[k], status=int(result.status), success=bool(result.success),
                          iterations=int(result.nit), evaluations=int(result.nfev), finite=finite,
                          reason=[term for term in terms if term in message],
                          initial_norm=size if np.isfinite(size) else None,
                          finite_difference=numeric if np.isfinite(numeric) else None,
                          final_max_gradient=float(np.abs(result.jac).max()) if finite["gradient"] else None))
        return result

    try:
        with patch.object(model, "minimize", probe):
            train(items, {x.key: signals[x.key] for x in items})
    except ValueError as exc:
        if str(exc) != "optimizer" or not calls:
            raise
        stop = "optimizer"
    else:
        stop = "first_fold_converged"
    return dict(stop=stop, calls=calls, numpy=np.__version__, scipy=scipy.__version__,
                model_accepted=False, graded=False, held_access=False)


def worker(folder, config, prior, args):
    phase = "checks"
    try:
        require(os.environ.get("STYLETALK_DIAGNOSTIC") == str(os.getppid()), "supervisor")
        sys.path.insert(0, str(ROOT / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_styletalk_fit")
        checks = unittest.TextTestRunner(verbosity=2).run(suite)
        require(checks.testsRun == 21 and checks.wasSuccessful() and not checks.skipped, "tests")
        save(folder / "checks.json", dict(passed=checks.testsRun, utc=timestamp()))
        phase = "diagnose"
        require(verified(args.pin) == (config, prior), "lock")
        require(os.environ["STYLETALK_DIAGNOSTIC"] == str(os.getppid()), "supervision")
        result = diagnose(prior)
        result.update(completed=timestamp(), pin=args.pin, freeze=args.freeze, status_utc=args.status_utc)
        save(folder / "diagnostic.json", result)
        return 0
    except Exception as exc:
        save(folder / "failure.json", dict(utc=timestamp(), reason=code(exc), phase=phase))
        return 1


class DiagnosticGuard(Guard):
    def execute(self, folder):
        from guard_spoken_reasoning import THREAD_LIMITS

        self.stop = min(self.stop, self.start + self.limits["maximum_seconds"]) - self.limits["cleanup_seconds"]
        env = {k: os.environ[k] for k in ("LANG", "LC_ALL", "PATH", "TZ") if k in os.environ}
        env.update(dict.fromkeys(THREAD_LIMITS, "1"))
        env.update(STYLETALK_DIAGNOSTIC=str(os.getpid()), TMPDIR=str(folder), PYTHONNOUSERSITE="1", PYTHONHASHSEED="0",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        cmd = [sys.executable, "-B", "-u", __file__, *sys.argv[1:], "--child", folder.name]
        while time.monotonic() - self.start < self.limits["stable_preflight_seconds"]:
            self.check(launch=True)
            time.sleep(.05)
        self.check(launch=True)
        require(self.stop - time.monotonic() >= 12, "remaining_time")
        with (folder / "checks.log").open("xb") as log:
            proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                                    start_new_session=True, cwd=ROOT)
        try:
            while proc.poll() is None:
                try:
                    child = self.peak(proc.pid)
                except OSError:
                    if proc.poll() is not None:
                        break
                    raise
                self.check(child=child)
                try:
                    proc.wait(timeout=.025)
                except subprocess.TimeoutExpired:
                    pass
            self.check(child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            require(proc.returncode == 0, "worker_failed")
            self.log.update(checks=file_hash(folder / "checks.json"), diagnostic=file_hash(folder / "diagnostic.json"), ok=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=2)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--status-utc", type=int, required=True)
    parser.add_argument("--child")
    args = parser.parse_args()
    require(re.fullmatch("[0-9a-f]{40}", args.freeze), "freeze")
    config, lock = verified(args.pin)
    start, stop = window(config["schema"])
    require(start <= args.status_utc <= time.time() < stop, "window")
    require(WORK.resolve() == WORK, "output_path")
    if args.child:
        require(re.fullmatch(r"\d{8}T\d{12}Z", args.child), "folder")
        return worker(WORK / args.child, config, lock, args)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (WORK / "guard.lock").open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = WORK / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir()
        return DiagnosticGuard(config, args.pin, args.freeze).run(folder)


if __name__ == "__main__":
    raise SystemExit(main())

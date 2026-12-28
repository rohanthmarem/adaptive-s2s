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
from scripts.reasoning_styletalk_fit_stage import verified as original_verified
from scripts.reasoning_styletalk_stage import Guard, code, window

PLAN = ROOT / "experiments/reasoning/styletalk/fit_recovery_plan.json"
LOCK = PLAN.with_name("fit_recovery_lock.json")
WORK = ROOT / "out/reasoning/styletalk/fit_recovery"


def verified(pin):
    require(file_hash(LOCK) == pin, "recovery_lock")
    lock = read(LOCK)
    require(file_hash(PLAN) == lock["plan_sha256"], "registration")
    require(git_blob(Path(__file__).read_bytes()) == lock["script"], "recovery_source")
    for name, expected in lock["prior_receipts"].items():
        require(file_hash(PLAN.with_name(name)) == expected, "prior_receipt")
    original, files = original_verified(lock["original_lock"])
    require(files["test_count"] == lock["test_count"] == 21, "unchanged_tests")
    require(original["model"]["solver"]["maxiter"] == 300, "prior_solver")
    config = read(PLAN)
    original["schema"]["window_utc"] = config["schema"]["window_utc"]
    original["model"]["solver"]["maxiter"] = 2400
    require(original == config, "unauthorized_change")
    return config, lock


def observed_fit(config, folder, fit, model):
    import numpy as np

    original = model.minimize
    names = ("p", "t", *model.BLOCKS[:-1], model.ROTATED, "wide")
    calls = []

    def observe(fun, initial, **kwargs):
        settings = config["model"]["solver"]
        expected = {k: settings[k] for k in ("maxiter", "maxcor", "ftol", "gtol")}
        require(kwargs == dict(jac=True, method=settings["method"], options=expected), "solver_drift")
        result = original(fun, initial, **kwargs)
        index, axis = divmod(len(calls), 3)
        fold, head = divmod(index, len(names))
        message = str(result.message).upper()
        kind = next((s for s in ("RELATIVE", "REL_REDUCTION", "GRADIENT", "ITERATION", "ABNORMAL")
                     if s in message), "other")
        calls.append(dict(fold=fold if fold < 5 else "final", head=names[head], axis=model.NAMES[axis],
                          status=int(result.status), success=bool(result.success), reason=kind,
                          iterations=int(result.nit), evaluations=int(result.nfev),
                          finite=bool(np.isfinite(result.x).all() and np.isfinite(result.fun)),
                          max_gradient=float(np.abs(result.jac).max()) if np.isfinite(result.jac).all() else None))
        return result

    model.minimize = observe
    try:
        result = fit.run_fit(config, folder)
    finally:
        model.minimize = original
        save(folder / "convergence.json", calls)

    proofs = [fold["fit"] for fold in result["oof"]["folds"]] + [result["final"]["proof"]]
    require(len(proofs) == 6 and len(calls) == 6 * 3 * len(names), "missing_solver")
    for i, item in enumerate(calls):
        reported = proofs[i // (3 * len(names))]["iterations"][item["head"]][i % 3]
        require(item["success"] and item["finite"] and item["iterations"] == reported, "invalid_solver")
    require(result["final"]["registration"] == file_hash(PLAN), "ineffective_plan")
    result["solver_proof"] = dict(
        sha256=file_hash(folder / "convergence.json"), total=len(calls),
        maxiter=config["model"]["solver"]["maxiter"], over_previous_limit=sum(c["iterations"] > 300 for c in calls),
        max_used=max(c["iterations"] for c in calls), all_successful=all(c["success"] for c in calls),
        by_stage=[{head: [c["status"] for c in calls if c["fold"] == stage and c["head"] == head] for head in names}
                  for stage in (0, 1, 2, 3, 4, "final")],
        axes=model.NAMES, stages=(0, 1, 2, 3, 4, "final"),
    )
    return result


def worker(folder, config, lock, args):
    phase = "checks"
    try:
        require(os.environ.get("STYLETALK_RECOVERY") == str(os.getppid()), "supervisor")
        from scripts import reasoning_styletalk_fit as fit
        from scripts import reasoning_styletalk_model as model

        require(model.SOLVER is fit.SOLVER and model.SOLVER["maxiter"] == 300, "original_solver")
        model.SOLVER["maxiter"] = config["model"]["solver"]["maxiter"]
        fit.PLAN = PLAN
        fit.validate_plan(config)
        sys.path.insert(0, str(ROOT / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_styletalk_fit")
        checks = unittest.TextTestRunner(verbosity=2).run(suite)
        require(checks.testsRun == lock["test_count"] and checks.wasSuccessful() and not checks.skipped, "tests")
        save(folder / "checks.json", dict(passed=checks.testsRun, utc=timestamp()))
        phase = "training"
        require(verified(args.pin) == (config, lock), "lock")
        require(time.time() < window(config["schema"])[1] and os.environ["STYLETALK_RECOVERY"] == str(os.getppid()),
                "supervision")
        result = observed_fit(config, folder, fit, model)
        require(verified(args.pin) == (config, lock), "changed_code")
        result.update(status_epoch=args.status_utc, freeze=args.freeze, lock=args.pin, completed=timestamp())
        save(folder / "training.json", result)
        return 0
    except Exception as exc:
        save(folder / "failure.json", dict(utc=timestamp(), reason=code(exc), phase=phase))
        return 1


class RecoveryGuard(Guard):
    def execute(self, folder):
        from guard_spoken_reasoning import THREAD_LIMITS

        self.stop = min(self.stop, self.start + self.limits["maximum_seconds"]) - self.limits["cleanup_seconds"]
        env = {k: os.environ[k] for k in ("LANG", "LC_ALL", "PATH", "TZ") if k in os.environ}
        env.update(dict.fromkeys(THREAD_LIMITS, "1"))
        env.update(STYLETALK_RECOVERY=str(os.getpid()), TMPDIR=str(folder), PYTHONNOUSERSITE="1", PYTHONHASHSEED="0",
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
            self.log.update(checks=file_hash(folder / "checks.json"), training=file_hash(folder / "training.json"),
                            predictor=file_hash(folder / "predictor.json"),
                            convergence=file_hash(folder / "convergence.json"), ok=True)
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
        return RecoveryGuard(config, args.pin, args.freeze).run(folder)


if __name__ == "__main__":
    raise SystemExit(main())

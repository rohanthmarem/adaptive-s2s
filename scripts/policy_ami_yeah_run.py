from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import sys
import time
import unittest
from pathlib import Path

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_guard as guard
from scripts.policy_ami_yeah import floor, require

BASE = "99a9226b5a835d9d95cb08ea3276b9b45ffbb271"
CENSUS = "6b9a4153ebbe1f47978334426b541018c0062535"
LIMITS = {"checks": (180, 90), "seal": (380, 300), "score": (200, 120)}
DIRECTORY = study.PLAN.parent.relative_to(floor.ROOT)
PERMIT = DIRECTORY / "execution.json"
HOST = "scripts/policy_ami_yeah_guard.py"
SOURCES = [
    HOST,
    "scripts/policy_ami_yeah_features.py",
    "scripts/policy_ami_yeah_model.py",
    "scripts/policy_ami_yeah_score.py",
    "scripts/policy_ami_yeah_seal.py",
    "scripts/policy_ami_yeah_run.py",
    "scripts/reasoning_floor_model.py",
    "scripts/reasoning_floor_context.py",
    "tests/test_policy_ami_yeah_heads.py",
]


def committed(commit, names):
    require(re.fullmatch("[0-9a-f]{40}", commit), "need complete commit")
    paths = list(map(str, names))
    tree = guard.output("git", "ls-tree", commit, "--", *paths)
    hashes = {}
    for line in tree.splitlines():
        fields, name = line.split("\t")
        mode, kind, digest = fields.split()
        path = floor.ROOT / name
        require(mode == "100644" and kind == "blob" and path.resolve() == path, "invalid source")
        raw = path.read_bytes()
        require(hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == digest, "unfrozen file")
        hashes[name] = hashlib.sha256(raw).hexdigest()
    require(set(paths) == set(hashes), "incomplete freeze")
    return hashes


def sources(freeze):
    baseline = committed(BASE, [path for path in guard.SOURCES if path != HOST])
    baseline[HOST] = hashlib.sha256(guard.output("git", "show", f"{BASE}:{HOST}").encode()).hexdigest()
    evidence = committed(CENSUS, [DIRECTORY / name for name in
                                  ("synthetic.json", "synthetic.host3.json", "join.host3.json")])
    for name in ("synthetic.host3.json", "join.host3.json"):
        data = json.loads((DIRECTORY / name).read_bytes())
        require(data["ok"] and data["sources"] == baseline and data["freeze"] == BASE, "invalid census source")
    return baseline | evidence | committed(freeze, SOURCES)


def previous(commit, name, current):
    path = DIRECTORY / f"{name}.json"
    digest = committed(commit, [path])[str(path)]
    prior = json.loads(path.read_bytes())
    require(prior["stage"] == name and prior["ok"] and prior["freeze"] == current["freeze"]
            and prior["sources"] == current["sources"] and "result" in prior
            and prior["pressure"] == 1 and not prior["swapouts"] and not prior["growth_mib"]
            and prior["peak_mib"] < LIMITS[name][0], "missing prior proof")
    current[name + "_sha256"] = digest
    return prior


def checks():
    sys.path.insert(0, str(floor.ROOT / "tests"))
    suite = unittest.defaultTestLoader.loadTestsFromNames(["test_policy_ami_yeah", "test_policy_ami_yeah_heads"])
    result = unittest.TextTestRunner(failfast=True).run(suite)
    require(result.wasSuccessful() and result.testsRun == 44 and not result.skipped, "synthetic checks failed")
    return {"passed": result.testsRun}


def dispatch(stage, record, test_proof, seal_proof):
    if stage == "checks":
        return checks()
    checked = previous(test_proof, "checks", record)
    require(checked["result"]["passed"] == 44, "incomplete tests")
    from scripts import policy_ami_yeah_seal as analysis

    if stage == "score":
        frozen = previous(seal_proof, "seal", record)
        require(frozen["checks_sha256"] == record["checks_sha256"], "changed test proof")
    with (study.OUT / f"{stage}.reservation").open("x") as reservation:
        reservation.write(floor.line({"freeze": record["freeze"], "stage": stage, "start": guard.now()}))
    if stage == "seal":
        return analysis.seal()
    return analysis.score(frozen["result"])


class Monitor(guard.Guard):
    def check(self, *_):
        super().check()
        if self.busy:
            return
        for pid in self.policy["retired"]:
            try:
                os.getpgid(pid)
            except ProcessLookupError:
                continue
            raise SystemExit("retired controller present")


def run(stage, freeze, permit, start, end, test_proof=None, seal_proof=None):
    cap, limit = LIMITS[stage]
    require(sys.platform == "darwin" and Path.cwd() == floor.ROOT, "local Mac only")
    require(start <= time.time() < end - 10 and end - start <= limit, "outside approved window")
    require(bool(test_proof) == (stage != "checks") and bool(seal_proof) == (stage == "score"), "prior locks")
    require(not {"torch", "numpy", "mlx", "transformers", "onnxruntime"} & sys.modules.keys(), "early imports")
    raw = PERMIT.read_bytes()
    policy = json.loads(raw)
    revision = policy["revision"]
    require(re.fullmatch("host[0-9]+", revision), "wrong admission revision")
    record = {"stage": stage, "cap_mib": cap, "started": guard.now(), "from": start, "until": end,
              "ok": False, "freeze": freeze, "permit": permit, "revision": revision}
    path = study.OUT / f"{stage}.{revision}.json"
    with (study.OUT / "study.lock").open("a") as lock, path.open("x") as fp:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            monitor = Monitor(cap, end, record, policy)
            monitor.synthetic_allowance = stage == "checks" and cap == 180
            record["minimum_launch_gib"] = 8 if monitor.synthetic_allowance else 9
            os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")
            monitor.ready()
            signal.signal(signal.SIGALRM, monitor.check)
            signal.setitimer(signal.ITIMER_REAL, 0.08, 0.08)
            record["admission_sha256"] = committed(permit, [PERMIT])[str(PERMIT)]
            require(hashlib.sha256(raw).hexdigest() == record["admission_sha256"], "admission changed")
            record["sources"] = sources(freeze)
            result = dispatch(stage, record, test_proof, seal_proof)
            require(not {"torch", "mlx", "transformers", "onnxruntime"} & sys.modules.keys(), "non-CPU import")
            monitor.next_scan = 0
            monitor.check()
            signal.setitimer(signal.ITIMER_REAL, 0)
            record.update(result=result, ok=True)
        except BaseException as exc:
            record["error"] = type(exc).__name__
            if isinstance(exc, (ValueError, SystemExit)):
                record["stop"] = str(exc)[:120]
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            record["finished"] = guard.now()
            fp.write(floor.line(record))
            summary = {k: v for k, v in record.items() if k not in ("sources", "result")}
            if record["ok"]:
                if stage == "checks":
                    summary.update(result)
                elif stage == "seal":
                    summary.update({k: result[k] for k in ("evaluation", "parameters_sha256", "predictions_sha256")})
                else:
                    main = result["offset"]["all"]
                    summary["primary"] = main["delta_vs_reference"]["combined"]
                    summary["matching"] = main["matching"]
            print(floor.line(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=LIMITS)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--permit", required=True)
    parser.add_argument("--start", type=guard.utc, required=True)
    parser.add_argument("--end", type=guard.utc, required=True)
    parser.add_argument("--test-proof")
    parser.add_argument("--seal-proof")
    run(**vars(parser.parse_args()))

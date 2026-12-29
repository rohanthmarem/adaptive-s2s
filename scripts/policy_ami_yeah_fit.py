from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import sys
import time
from hashlib import sha256
from pathlib import Path

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_guard as guard
from scripts import policy_ami_yeah_run as runner
from scripts.policy_ami_yeah import floor, require
from scripts.policy_ami_yeah_headers import HeaderMonitor

FREEZE = "c63b305c46d0c67feb49564e9be5ccc4d4e7063a"
CHECKS = "bc1494015ca3d9278c535aec41603c0abf37f698"
HEADERS = "df0591b1394d62572a0f52c18dd024118ea2b274"
REFUSAL = "992f1ccc4da3078e6f7f3b508d1bd5444dd6fc0a"
LAUNCHER = "scripts/policy_ami_yeah_fit.py"


class FitMonitor(HeaderMonitor):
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


def run(permit, start, end):
    cap, limit = runner.LIMITS["seal"]
    require(sys.platform == "darwin" and floor.ROOT == Path.cwd(), "local Mac only")
    require(start <= time.time() < end - 10 and end - start <= limit, "outside approved window")
    require(not {"torch", "numpy", "mlx", "transformers", "onnxruntime"} & sys.modules.keys(), "early imports")
    raw = runner.PERMIT.read_bytes()
    policy = json.loads(raw)
    revision = policy["revision"]
    require(revision == "host9" and not policy["remote_groups"] and "remote_parent" not in policy, "permit")
    require(cap == 380 and policy["seal_launch_gib"] == 8, "wrong seal limits")
    record = {"stage": "seal", "cap_mib": cap, "started": guard.now(), "from": start, "until": end,
              "ok": False, "freeze": FREEZE, "permit": permit, "revision": revision,
              "minimum_launch_gib": 8, "active_gib": 7}
    path = study.OUT / f"seal.{revision}.json"
    with (study.OUT / "study.lock").open("a") as lock, path.open("x") as receipt:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            monitor = FitMonitor(cap, end, record, policy)
            os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")
            monitor.ready()
            signal.signal(signal.SIGALRM, monitor.check)
            signal.setitimer(signal.ITIMER_REAL, 0.08, 0.08)
            pins = runner.committed(permit, [runner.PERMIT, LAUNCHER])
            record["admission_sha256"] = pins[str(runner.PERMIT)]
            require(record["admission_sha256"] == sha256(raw).hexdigest(), "admission changed")
            record["launcher"] = pins[LAUNCHER]
            record["monitor"] = runner.committed(HEADERS, ["scripts/policy_ami_yeah_headers.py"])
            record["previous_stop"] = runner.committed(REFUSAL, [runner.DIRECTORY / "seal.host8.json"])
            record["sources"] = runner.sources(FREEZE)
            result = runner.dispatch("seal", record, CHECKS, None)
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
            receipt.write(floor.line(record))
            summary = {k: v for k, v in record.items() if k not in ("sources", "result")}
            if record["ok"]:
                summary.update({k: result[k] for k in ("evaluation", "parameters_sha256", "predictions_sha256",
                                                       "labels_opened", "fit_seconds", "total_seconds", "timing")})
            print(floor.line(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--permit", required=True)
    parser.add_argument("--start", type=guard.utc, required=True)
    parser.add_argument("--end", type=guard.utc, required=True)
    run(**vars(parser.parse_args()))

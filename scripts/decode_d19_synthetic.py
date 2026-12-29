from __future__ import annotations

import os
import resource
import signal
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_pilot as pilot
from scripts import decode_d18b_synthetic as isolated
from scripts.decode_d18_launch import interrupt, locked, parse
from scripts.decode_d18_pilot_guard import require

ENTRY = Path("scripts/decode_d19_synthetic.py")
ROOT = Path("experiments/decode/d19")
SLOT = ROOT / "synthetic.slot.json"
START = "2026-12-29T11:42:05Z"


class Synthetic(pilot.Study):
    def __init__(self, report, study):
        self.report = report


def registered(record):
    require(record["stage"] == "synthetic" and record["release"] == START
            and record["grant_sha256"] is None and record["prior_sha256"] is None, "stage")
    spec = parse(locked(SLOT, record["registration_sha256"]))
    require(spec["start"] == START and spec["suites"] == {"tests.test_decode_d19": 29}
            and spec["floors"] == isolated.FLOORS and spec["attempts"] == 1
            and spec["controllers_absent"] is True and spec["cap_mib"] == 512
            and spec["deadline"] == "2026-12-29T11:44:05Z" and spec["explicit_go"] is True, "scope")
    pilot.verify(spec["files"])
    proposal = parse(locked(ROOT / "proposal.json", spec["files"][str(ROOT / "proposal.json")]))
    require(proposal["synthetic"]["required_tests"] == 29, "count")
    pilot.verify(proposal["sha256"])
    return spec, spec, None, None, None


def checks(spec, emit):
    counts = original_checks(spec, emit)
    require(not {"mlx", "mlx_lm", "torch", "numpy", "transformers"}.intersection(sys.modules), "imports")
    return counts


original_checks = pilot.checks


def main():
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(__file__).absolute() == ENTRY.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)
    option, *args = sys.argv[1:]
    require((option == "--worker" and len(args) == 5 and args[0] == "synthetic" and args[2] == "0")
            or (option == "--go-synthetic" and len(args) == 1), "arguments")
    pilot.Supervisor = isolated.SyntheticSupervisor
    pilot.Study = Synthetic
    pilot.LAUNCHER = ENTRY
    pilot.registered = registered
    pilot.path = lambda stage, name: ROOT / f"synthetic.{name}.json"
    if option == "--worker":
        pilot.checks = isolated.continuation.observed(checks)
        return pilot.child(*args)
    return pilot.run("synthetic", args[0], START)


if __name__ == "__main__":
    raise SystemExit(main())

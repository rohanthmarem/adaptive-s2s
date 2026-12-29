from __future__ import annotations

import os
import resource
import signal
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18b_bridge as bridge
from scripts.decode_d18_launch import interrupt
from scripts.decode_d18_pilot_guard import require

ENTRY = Path("scripts/decode_d18b_bridge_slot.py")
ROOT = bridge.ROOT / "r1"


def registered(record):
    require(record["stage"] == "synthetic", "stage")
    bundle = bridge.registered(record)
    slot = bundle[0]
    require(slot["slot_launcher"] == str(ENTRY) and str(ENTRY) in slot["slot_files"]
            and slot["bridge_sha256"] == "d2f666bef83868b9895fc41574bc8401841a655d70b60a87b1c82116c45a7ed9"
            and slot["required_checks"] == 28 and slot["previous_commit"] == "3a2dbe6c", "pin")
    bridge.pilot.verify(slot["slot_files"])
    return bundle


def main():
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(__file__).absolute() == ENTRY.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)
    option, *args = sys.argv[1:]
    require((option == "--worker" and len(args) == 5 and args[0] == "synthetic" and args[2] == "0")
            or (option == "--go-synthetic" and len(args) == 2), "stage")
    pilot = bridge.pilot
    pilot.Supervisor = bridge.supervisor("synthetic")
    pilot.LAUNCHER = ENTRY
    pilot.REGISTRATION = ROOT / "pilot.synthetic.slot.json"
    pilot.registered = registered
    pilot.path = lambda stage, name: ROOT / f"pilot.{stage}.{name}.json"
    if option == "--worker":
        pilot.checks = bridge.continuation.observed(pilot.checks)
        return pilot.child(*args)
    return pilot.run("synthetic", *args)


if __name__ == "__main__":
    raise SystemExit(main())

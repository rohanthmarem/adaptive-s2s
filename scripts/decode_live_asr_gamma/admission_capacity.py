from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

from .admission import run

MODULE = "decode_live_asr_gamma.admission_capacity"
AUTH = run.ROOT / "capacity.authorization.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    run.slot("census")
    sys.addaudithook(run.offline)
    grant = json.loads(AUTH.read_bytes())
    if json.loads(run.SLOT.read_bytes())["capacity_authorization"] != digest(AUTH):
        raise SystemExit("Changed external authorization")
    if any(digest(path) != value for path, value in grant["pins"].items()):
        raise SystemExit("Changed refusal or registration")

    from . import width_replication as trial

    verify = trial.verify_guard

    def authorized():
        verify()
        revised = dict(trial.GUARD)
        for key, (prior, approved) in grant["delta"].items():
            if revised[key] != prior:
                raise SystemExit("Unexpected original memory floor")
            revised[key] = approved
        if grant["delta"] != {
            "preflight_available_gib": [9.9, 9.2],
            "each_worker_launch_available_gib": [9.9, 9.2],
            "live_available_gib": [8.9, 7.1],
        }:
            raise SystemExit("Unexpected runtime adjustment")
        trial.GUARD = revised
        trial.LAUNCH_GIB = revised["preflight_available_gib"]

    with patch.object(trial, "verify_guard", authorized), patch.object(run, "MODULE", MODULE):
        run.main()


if __name__ == "__main__":
    main()

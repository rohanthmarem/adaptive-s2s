from __future__ import annotations

import argparse
import json
import re
from unittest.mock import patch

from scripts import policy_ami_yeah_export as export
from scripts.policy_ami_yeah_export import c1, floor, guard, require, runner

SOURCE = "scripts/policy_ami_yeah_registered.py"
FREEZE = "f3b0ea9f3b9f115da812c886efde7e869ee3ef15"
STOP = "e5c84947e991a510d681932772c4ae6c20c4b945"
FIRST = runner.DIRECTORY / "checks.d1_01.json"
FINGERPRINT = "32ec067756b6ef41a3ccb0754f3cfc89eebce62ae846eddbab07ffd343dd2267"
EXTRA = [
    [21062, 20957, 20957, "python3.12", FINGERPRINT],
    [80744, 80632, 80632, "python3.12", FINGERPRINT],
]


def admission(commit, policy):
    source = runner.committed(commit, [SOURCE])[SOURCE]
    original = runner.committed(c1.AUTHORITY, [runner.PERMIT])[str(runner.PERMIT)]
    require(json.loads(runner.PERMIT.read_bytes()) == policy and policy["revision"] == "host9"
            and not policy["remote_groups"] and "remote_parent" not in policy, "changed host9 policy")
    helpers = policy["meetings_helpers"]
    require(len(helpers) == 5 and all(h[3:] == ["python3.12", FINGERPRINT] for h in helpers)
            and len({h[0] for h in helpers + EXTRA}) == 7, "unexpected meetings helper list")
    refusal = runner.committed(STOP, [FIRST])[str(FIRST)]
    first = json.loads(FIRST.read_bytes())
    require(first["ok"] is False and first["stage"] == "checks" and first["attempt"] == "d1_01"
            and first["freeze"] == FREEZE and first["stop"] == "other_controller_21062"
            and first["scans"] == 0 and "result" not in first
            and floor.digest(export.DEST / FIRST.name) == refusal, "changed admission history")
    return {"commit": commit, "source_sha256": source, "original_sha256": original,
            "stop_commit": STOP, "stop_sha256": refusal, "additional_meetings_helpers": EXTRA}


def launch(registration, **options):
    require(options["freeze"] == FREEZE, "use the original frozen exporter")

    class Registered(export.Monitor):
        def __init__(self, cap, end, record, policy):
            super().__init__(cap, end, record, policy)
            binding = admission(registration, policy)
            previous = options["previous"]
            if previous:
                require(re.fullmatch(r"[a-z]+\.[a-z0-9_]+", previous), "invalid previous receipt")
                path = runner.DIRECTORY / f"{previous}.json"
                runner.committed(options["proof"], [path])
                require(json.loads(path.read_bytes())["host_registration"] == binding, "different registration")
            record["host_registration"] = binding
            self.policy = policy | {"meetings_helpers": policy["meetings_helpers"] + EXTRA}

    with patch.object(export, "Monitor", Registered):
        export.run(**options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=export.LIMITS)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--start", type=guard.utc, required=True)
    parser.add_argument("--end", type=guard.utc, required=True)
    parser.add_argument("--proof")
    parser.add_argument("--previous")
    parser.add_argument("--shards", type=int)
    launch(**vars(parser.parse_args()))

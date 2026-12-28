from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

from .cadence import cohort, plan, run
from .cadence.plan import inputs as inherited_inputs
from .cadence.plan import source
from .zero import resources
from .zero.resources import supervise as guarded_worker

MODULE = "decode_live_asr_gamma.cadence_secondary"
PRIMARY = plan.ROOT
ROOT = PRIMARY.with_name("cadence_secondary")
PRIVATE = plan.PRIVATE.with_name("cadence_secondary")
SCHEDULE = ROOT / "preregistration.json"
LOCK = ROOT / "registration.json"
PREPARE = PRIVATE / "prepare"


def git_blob(path):
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        while data := stream.read(131072):
            digest.update(data)
    return digest.hexdigest()


def inputs():
    spec = source.read(SCHEDULE)
    files = inherited_inputs()
    original = source.read(PRIMARY / "schedule.json")
    disposition = source.read(PRIMARY / "disposition.json")
    if (
        spec["module"] != MODULE or spec["scope"] != "secondary_only"
        or any(spec[k] != original[k] for k in ("base", "scoring", "steps", "freeze"))
        or spec["primary"]["runner"] != disposition["runner_commit"]
        or spec["primary"]["proposal"] != disposition["proposal_commit"]
        or disposition["sha256"] != source.digest(PRIMARY / "checks.failure.json")
        or disposition["state"] != "blocked_before_stability_period"
        or disposition["scored_pairs"] or disposition["native_workers"]
        or disposition["prepared_windows"] or disposition["performance_decision"] is not None
        or not (ROOT / "prior.json").samefile(PRIMARY / "prior.json")
    ):
        raise ValueError("Changed primary evidence or replication scope")
    pinned = spec["git_blobs"]
    local = set(files) - set(pinned) - {str(SCHEDULE), str(ROOT / "prior.json")}
    if local != set(spec["runtime_manifest_paths"]):
        raise ValueError("Unexpected provenance coverage")
    for name, expected in pinned.items():
        path = Path(name)
        if git_blob(path) != expected:
            raise ValueError("Changed registered source " + name)
        if name not in files:
            files[name] = source.digest(path)
    return files


def launch(guard, destination, action, block, arm):
    with patch.object(resources, "MODULE", MODULE):
        return guarded_worker(guard, destination, action, block, arm)


def main():
    with (
        patch.multiple(plan, ROOT=ROOT, PRIVATE=PRIVATE, SCHEDULE=SCHEDULE, LOCK=LOCK, inputs=inputs),
        patch.multiple(run, ROOT=ROOT, PRIVATE=PRIVATE),
        patch.multiple(cohort, PRIVATE=PRIVATE, HOME=PREPARE, PANEL=PREPARE / "panel.json"),
        patch.object(resources, "supervise", launch),
    ):
        run.main()


if __name__ == "__main__":
    main()

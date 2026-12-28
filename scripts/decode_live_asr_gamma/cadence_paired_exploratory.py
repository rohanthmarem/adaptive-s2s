import resource
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

from . import cadence_paired_secondary as secondary
from .cadence_paired import panel, protocol, run
from .cadence_paired.protocol import git_blob, limits, source
from .zero import resources

MODULE = "decode_live_asr_gamma.cadence_paired_exploratory"
ROOT = protocol.ROOT.with_name("cadence_paired_exploratory")
PRIVATE = protocol.PRIVATE.with_name(ROOT.name)
REGISTRY = ROOT / "preregistration.json"
LOCK = ROOT / "registration.json"
PREPARE = PRIVATE / "prepare"
PANEL = PREPARE / "panel.json"
CODE = Path("scripts/decode_live_asr_gamma/cadence_paired_exploratory.py")
ORIGINAL_VALIDATE = panel.validate
HISTORICAL = limits.GUARD
LAUNCH_GIB = 9.9
GUARD = HISTORICAL | {"preflight_available_gib": LAUNCH_GIB, "each_worker_launch_available_gib": LAUNCH_GIB}


class Preflight(resources.Preflight):
    def observe(self, peak=0):
        reason = resources.base.Guard.observe(self, peak)
        files, self.outs = resources.counters(self.slot.memory.stats)
        if self.samples == 0:
            self.first = monotonic()
            if abs(files - self.file) > 0.25:
                return "counter_mismatch"
        self.samples += 1
        self.file = files
        self.minimum = min(self.minimum, self.file)
        if reason:
            return reason
        if self.max_level != 1 or self.slot.minimum_gb < LAUNCH_GIB or self.minimum < 5.3:
            return "insufficient_preflight_headroom"
        if self.outs != self.initial or self.growth > 0 or self.slot.minimum_swap_mib < 800:
            return "swap"
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= (400 if self.preparing else 2016) * 2**20:
            return "resident_cap"
        return None


def verify_boundaries():
    pages = 6 * 2**30 // resource.getpagesize()
    memory = SimpleNamespace(stats=SimpleNamespace(remaining=[0, 0, 0, 5, 0, pages]))
    for available, expected in ((9.9, None), (9.899, "insufficient_preflight_headroom")):
        sample = SimpleNamespace(available=available, used=0, free=800, pressure=1)
        check = Preflight.__new__(Preflight)
        check.slot = SimpleNamespace(
            sample=lambda sample=sample: sample, memory=memory, minimum_gb=12, minimum_swap_mib=900,
        )
        check.end = datetime.now(UTC) + timedelta(seconds=30)
        check.samples = check.growth = check.max_level = check.low = 0
        check.minimum = check.file = 6
        check.initial = 5
        check.preparing = True
        if check.observe() != expected:
            raise ValueError("Changed preflight boundary")
    launch = {
        "pressure": 1, "samples": 20, "stable_s": 10, "swapouts": 5, "initial_swapouts": 5,
        "growth_mib": 0, "min_free_mib": 800, "available_gib": 9.9, "launch_available_gib": 9.9,
        "min_file_backed_gib": 5.3, "launch_file_backed_gib": 5.3,
    }
    live = launch | {"available_gib": 8.9, "min_file_backed_gib": 4.0}
    for preflight, sample, reason in (
        (True, launch, None),
        (True, launch | {"available_gib": 9.899}, "headroom"),
        (False, live, None),
        (False, live | {"launch_available_gib": 9.899}, "launch_headroom"),
        (False, live | {"available_gib": 8.899}, "headroom"),
        (False, live | {"pressure": 2}, "pressure"),
        (False, live | {"growth_mib": 0.001}, "swap_growth"),
        (False, live | {"swapouts": 6}, "swapouts"),
    ):
        if limits.violation(sample, preflight=preflight) != reason:
            raise ValueError("Unexpected exploratory resource boundary")


def pinned():
    with patch.object(protocol, "limits", SimpleNamespace(GUARD=HISTORICAL)):
        files = secondary.pinned()
    current = source.read(REGISTRY)
    previous = source.read(secondary.REGISTRY)
    if (
        git_blob(CODE) != current["authorization_git_blob"]
        or current["guard"] != previous["guard"] | {"launch_available_gib": LAUNCH_GIB}
        or any(current[k] != previous[k] for k in ("comparison", "panel", "implementation_git_blobs", "suites"))
        or limits.GUARD != GUARD or resources.limits.GUARD != GUARD
    ):
        raise ValueError("Changed exploratory registration")
    for name, expected in current["secondary_receipts"].items():
        path = secondary.ROOT / name
        protocol.require_digest(path, expected)
        files[str(path)] = expected
    prior = source.read(secondary.ROOT / "disposition.json")
    if (
        prior["state"] != "terminal_second_worker_launch_headroom"
        or prior["observed_windows"] != {"stock": 18, "cadence": 0}
        or prior["scored_pairs"] or prior["performance_decision"] is not None
        or (secondary.ROOT / "paired.valid.json").exists()
    ):
        raise ValueError("Unexpected secondary exposure")
    if not LOCK.exists():
        verify_boundaries()
        print("verified 10 exploratory guard boundaries", flush=True)
    files[str(CODE)] = source.digest(CODE)
    return files


def validate(rows):
    result = ORIGINAL_VALIDATE(rows)
    previous = source.read(secondary.ROOT / "prepare.json")["data"]
    if any(previous[k] != v for k, v in result.items()):
        raise ValueError("Changed prior reference, PCM sequence or block assignment")
    return result


def main():
    paths = dict(ROOT=ROOT, PREPARE=PREPARE, PANEL=PANEL, LOCK=LOCK)
    with (
        patch.object(limits, "GUARD", GUARD),
        patch.object(resources, "Preflight", Preflight),
        patch.multiple(protocol, **paths, PRIVATE=PRIVATE, MODULE=MODULE, REGISTRY=REGISTRY, pinned=pinned),
        patch.multiple(run, **paths, PRIVATE=PRIVATE, MODULE=MODULE),
        patch.multiple(panel, **paths, validate=validate),
    ):
        run.main()


if __name__ == "__main__":
    main()

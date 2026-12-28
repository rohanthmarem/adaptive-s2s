from __future__ import annotations

import os
import resource
import unittest
from datetime import UTC, datetime
from pathlib import Path

from ..cadence import plan
from ..cadence.plan import limits, source, stamp
from ..cadence_secondary import git_blob
from ..zero import resources

ROOT = plan.ROOT.with_name("cadence_paired")
PRIVATE = plan.PRIVATE.with_name("cadence_paired")
CODE = plan.CODE.with_name("cadence_paired")
PREPARE = PRIVATE / "prepare"
PANEL = PREPARE / "panel.json"
REGISTRY = ROOT / "preregistration.json"
LOCK = ROOT / "registration.json"
IMPLEMENTATION = ROOT.parent.parent / "implementation.json"
FEASIBILITY = ROOT.with_name("cadence_feasibility")
DESIGN = source.read(FEASIBILITY / "design.json")
CENSUS = source.read(FEASIBILITY / "census.json")
MODULE = "decode_live_asr_gamma.cadence_paired.run"
STAGES = ("register", "prepare", "paired")
LABELS = ("A", "B")


def exclude(event, args):
    if event not in ("open", "os.listdir", "os.scandir") or not args or not isinstance(args[0], (str, bytes)):
        return
    key = os.fsdecode(args[0]).casefold().replace("-", "").replace("_", "")
    if any(k in key for k in ("hcrc", "maptask", "icsi")):
        raise PermissionError("Outside the AMI study")


def validate_slot(stage, grant, registry_hash, now):
    earliest, latest = map(datetime.fromisoformat, grant["approved_utc"])
    if (
        stage not in STAGES or stage != grant["stage"] or registry_hash != grant["preregistration_sha256"]
        or earliest.tzinfo != UTC or latest.tzinfo != UTC
        or not earliest <= now < latest
        or (latest - earliest).total_seconds() > DESIGN["resources"]["stages_s"][stage]
    ):
        raise SystemExit("Missing valid exclusive CPU slot")
    return [earliest.isoformat(), latest.isoformat()]


def grant_for(stage):
    path = ROOT / f"{stage}.slot.json"
    if not path.is_file():
        raise SystemExit("No exclusive CPU slot authorized for this stage")
    return source.read(path)


def slot(stage):
    grant = grant_for(stage)
    bounds = validate_slot(stage, grant, source.digest(REGISTRY), datetime.now(UTC))
    os.environ[plan.PREFIX + "FROM"], os.environ[plan.PREFIX + "UNTIL"] = bounds
    return bounds


def require_digest(path, expected):
    if source.digest(path) != expected:
        raise ValueError("Changed study dependency " + str(path))


def pinned():
    spec = source.read(REGISTRY)
    basis, freeze = DESIGN["basis"], DESIGN["freeze"]
    history = Path(freeze["reference_registration"])
    require_digest(history, freeze["reference_registration_sha256"])
    previous = source.read(history)
    if (
        spec["module"] != MODULE or spec["steps"] != list(STAGES)
        or previous["limits"] != limits.GUARD or not previous["historical_match"]
        or previous["order"] != [list(pair) for pair in plan.ORDER]
        or DESIGN["pairing"]["order"] != [[LABELS[i], arm] for i, arm in plan.ORDER]
        or DESIGN["pairing"]["slots_per_block"] != plan.STUDY["each_partition"]
        or DESIGN["endpoint_and_quality"]["gate"] != plan.STUDY["gate"]
        or CENSUS["icsi"]["evaluated"] or CENSUS["asr_outputs"] or CENSUS["audio_verified"]
        or CENSUS["ami"]["coverage"]["gap608"] != basis["exposure"]
        or CENSUS["ami"]["capacity"]["gap608"]["witness"]["all"] != DESIGN["panel"]["expected"]
    ):
        raise ValueError("Changed controls or population")
    files = dict(previous["files"])
    for additions in (
        freeze["pinned_source_sha256"], CENSUS["metadata_sha256"],
        {
            str(history): freeze["reference_registration_sha256"],
            str(FEASIBILITY / "design.json"): spec["design_sha256"],
            basis["census"]: basis["census_sha256"], basis["census_policy"]: basis["policy_sha256"],
            DESIGN["panel"]["private_catalog"]: basis["private_catalog_sha256"],
            str(REGISTRY): source.digest(REGISTRY),
        },
    ):
        for key, value in additions.items():
            if files.setdefault(key, value) != value:
                raise ValueError("Contradictory source pins " + key)
    for row, folder in zip(DESIGN["previous_trials"], ("cadence", "cadence_secondary"), strict=True):
        path = ROOT.with_name(folder) / "disposition.json"
        require_digest(path, row["disposition_sha256"])
        record = source.read(path)
        if (
            record["state"] != row["disposition"] or record["scored_pairs"]
            or record["performance_decision"] is not None
        ):
            raise ValueError("Previous study no longer terminal")
        files[str(path)] = row["disposition_sha256"]
    code = {str(p): git_blob(p) for p in sorted(CODE.glob("*.py"))}
    if code != spec["implementation_git_blobs"]:
        raise ValueError("Unregistered study implementation")
    return files | {name: source.digest(Path(name)) for name in code}


def deferred(name):
    return name.startswith(("data/", "out/")) or name in {
        str(ROOT.parent.parent / "inputs.json"), "experiments/encoder_v6/audio_call_predictions.json",
    }


def verify_files(files, *, prepare=False):
    for name, expected in files.items():
        if deferred(name) == prepare:
            require_digest(Path(name), expected)


def register():
    from ..cadence import test_runner, test_schedule
    from . import test_paired

    if PRIVATE.exists() or LOCK.exists():
        raise FileExistsError("Prior registration or setup")
    guard = resources.Preflight(True)

    def check():
        guard.require()
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 80 * 2**20:
            raise SystemExit("Registration memory limit")

    def checks():
        files = pinned()
        verify_files(files)
        for path in sorted(CODE.glob("*.py")):
            compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
        tests = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(module) for module in (
            test_schedule, test_runner, test_paired,
        ))
        expected = source.read(REGISTRY)["synthetic_cases"]
        if tests.countTestCases() != expected:
            raise ValueError("Different synthetic coverage")
        result = unittest.TextTestRunner().run(tests)
        if not result.wasSuccessful() or result.skipped or result.testsRun != expected:
            raise SystemExit("Incomplete synthetic checks")
        return files, result.testsRun

    try:
        guard.start()
        files, count = limits.watched(checks, check)
        check()
        slot("register")
        source.freeze(LOCK, {
            "utc": stamp(), "files": files, "authorization": grant_for("register"),
            "deferred_to_guarded_prepare": sorted(k for k in files if deferred(k)),
            "order": plan.ORDER, "limits": limits.GUARD, "tests": count,
            "guard": guard.record(), "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        })
    except BaseException:
        source.freeze(ROOT / "register.guard.json", guard.record())
        raise


def verify():
    data = source.read(LOCK)
    files = pinned()
    if (
        (ROOT / "register.interrupted.json").exists() or (ROOT / "register.guard.json").exists()
        or data["authorization"] != grant_for("register") or data["files"] != files
        or data["limits"] != limits.GUARD or data["order"] != [list(pair) for pair in plan.ORDER]
        or data["tests"] != source.read(REGISTRY)["synthetic_cases"] or data["peak_mib"] >= 80
        or data["deferred_to_guarded_prepare"] != sorted(k for k in files if deferred(k))
    ):
        raise ValueError("Changed registration")
    validate_slot("register", data["authorization"], source.digest(REGISTRY), datetime.fromisoformat(data["utc"]))
    limits.check(data["guard"], preflight=True)
    verify_files(files)
    return source.digest(LOCK)

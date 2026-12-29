from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import stat
import sys
import unittest
from datetime import UTC, datetime
from importlib.machinery import ModuleSpec
from pathlib import Path

ROOT = Path("experiments/decode/d18")
SPEC = ROOT / "registration.json"
PROPOSAL = ROOT / "proposal.json"
VECTORS = Path("tests/test_decode_d18_cases.json")
CENSUS = Path("experiments/decode/live_asr/gamma/cadence_feasibility/census.json")
CATALOG = Path("out/decode/live_asr/gamma/cadence_feasibility/catalog.json")
HELPER = Path("scripts/decode_live_asr_gamma/cadence_feasibility/eligibility.py")
SOURCES = {
    Path("scripts/decode_d18_launch.py"), Path("scripts/decode_d18_guard.py"),
    Path("scripts/decode_d18_meta.py"), HELPER,
    Path("scripts/decode_live_asr_gamma/efficient/thread_count.py"), Path("tests/test_decode_d18_meta.py"),
}
SLOTS = {
    "synthetic": ["2026-12-29T04:29:00+00:00", "2026-12-29T04:31:00+00:00"],
    "metadata": ["2026-12-29T04:32:00+00:00", "2026-12-29T04:33:00+00:00"],
}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def parse(blob):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate_key")
        return result

    def invalid(_):
        raise ValueError("nonfinite_number")

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite_number")
        return number

    return json.loads(blob.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid, parse_float=finite)


def locked(path, pin):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= 512 * 1024:
            raise ValueError("file_scope")
        blob = os.read(fd, info.st_size + 1)
        if len(blob) != info.st_size or sha(blob) != pin:
            raise ValueError("file_pin")
        return blob
    finally:
        os.close(fd)


def save(path, data):
    blob = (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    with path.open("xb") as output:
        output.write(blob)
    return sha(blob)


class Access:
    def __init__(self, phase):
        self.phase = phase
        self.readable = {p.absolute() for p in SOURCES | {SPEC, PROPOSAL, VECTORS}}
        self.writable = {(ROOT / f"{phase}.{name}.json").absolute() for name in ("attempt", "result")}
        self.catalog_opens = 0
        self.stdlib = Path(os.__file__).parent

    def __call__(self, event, args):
        if event.startswith(("socket.", "subprocess.", "os.spawn", "os.fork", "os.exec", "os.posix_spawn")) or event in {
            "os.system", "os.chdir", "os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.link", "os.symlink",
        }:
            raise PermissionError("offline_single_process")
        if event == "ctypes.dlopen" and args[0] is not None:
            raise PermissionError("native_library")
        if event == "import" and args[0].split(".")[0] not in sys.stdlib_module_names | {"scripts", "tests"}:
            raise PermissionError("nonstdlib")
        if event not in {"open", "os.listdir", "os.scandir"}:
            return
        if not args or not isinstance(args[0], (str, bytes)):
            raise PermissionError("descriptor")
        path = Path(os.fsdecode(args[0])).absolute()
        standard = path.is_relative_to(self.stdlib) and "site-packages" not in path.parts and ".." not in path.parts
        if event != "open":
            if not standard:
                raise PermissionError("directory")
            return
        flags = args[2]
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            if path not in self.writable or not flags & os.O_EXCL:
                raise PermissionError("write_scope")
        elif standard and path.suffix in {".py", ".pyc", ".so"}:
            return
        elif path not in self.readable or (
            self.phase != "metadata" and path in {CATALOG.absolute(), CENSUS.absolute()}
        ):
            raise PermissionError("read_scope")
        if path.resolve() != path:
            raise PermissionError("path_alias")
        if path == CATALOG.absolute():
            self.catalog_opens += 1
            if self.catalog_opens != 1:
                raise PermissionError("repeated_catalog")


class PinnedSources:
    def __init__(self, blobs):
        self.modules = {".".join(p.with_suffix("").parts): (p, data) for p, data in blobs.items()}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.modules:
            return ModuleSpec(fullname, self)
        if any(name.startswith(fullname + ".") for name in self.modules):
            return ModuleSpec(fullname, None, is_package=True)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        path, data = self.modules[module.__name__]
        module.__file__ = str(path)
        exec(compile(data, str(path), "exec", dont_inherit=True), vars(module))


def admit(phase, now):
    begin, end = map(datetime.fromisoformat, SLOTS[phase])
    if not begin <= now < end:
        raise ValueError("outside_slot")
    return end


def prior_passed(prior, attempt, spec_pin):
    start = datetime.fromisoformat(attempt["start"])
    end = datetime.fromisoformat(prior["end"])
    cutoff = admit("synthetic", start)
    stats, result = prior["guard"], prior["counts"]
    if not (
        attempt["phase"] == prior["step"] == "synthetic" and attempt["registration_sha256"] == spec_pin
        and attempt["prior_sha256"] is None and all(prior[k] == v for k, v in attempt.items())
        and start < end < cutoff
        and prior["passed"] is True and "stop" not in prior and prior["catalog_opens"] == 0
        and result["tests"] > 0 and result["failures"] == result["errors"] == result["skipped"] == 0
        and stats["stable_s"] >= 10 and stats["growth_mib"] == 0 and stats["initial_swapouts"] == stats["swapouts"]
        and stats["pressure"] == stats["threads"] == 1 and 0 < stats["peak_bytes"] < 96 * 2**20
        and stats["preflight"]["min_free_inactive_gib"] >= 9.9 and stats["preflight"]["min_file_backed_gib"] >= 5.3
        and stats["min_free_inactive_gib"] >= 8.9 and stats["min_file_backed_gib"] >= 4
        and stats["min_free_swap_mib"] >= 800
    ):
        raise ValueError("synthetic_receipt")


def synthetic(data):
    from tests import test_decode_d18_meta

    cases = unittest.defaultTestLoader.loadTestsFromModule(test_decode_d18_meta)
    total = cases.countTestCases()
    result = unittest.TestResult()
    result.failfast = True
    cases.run(result)
    data["counts"] = {
        "tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "skipped": len(result.skipped),
    }
    if not total or result.testsRun != total or not result.wasSuccessful() or result.skipped or result.expectedFailures:
        data["counts"]["failed_case_sha256"] = [sha(case.id().encode()) for case, _ in result.failures + result.errors]
        raise ValueError("synthetic_suite")


def metadata(data, access, spec, proposal, read=locked):
    from scripts.decode_d18_meta import evaluate

    if data["phase"] != "metadata" or access.phase != "metadata":
        raise PermissionError("phase")
    attempt = ROOT / "synthetic.attempt.json"
    result = ROOT / "synthetic.result.json"
    access.readable.update((attempt.absolute(), result.absolute()))
    previous = parse(read(result, data["prior_sha256"]))
    prior_passed(previous, parse(read(attempt, previous["attempt_sha256"])), data["registration_sha256"])
    selection = proposal["selection"]
    if not (
        selection["census"] == str(CENSUS) and selection["helpers"] == str(HELPER)
        and selection["census_sha256"] == spec["census_sha256"]
        and selection["excluded_witness_sorted_ids_sha256"] == spec["paired_population_sha256"]
        and selection["catalog_sha256"] == spec["catalog_sha256"]
    ):
        raise ValueError("selection_pin")
    access.readable.add(CENSUS.absolute())
    census = parse(read(CENSUS, selection["census_sha256"]))
    if (census["catalog_sha256"] != selection["catalog_sha256"]
            or census["metadata_sha256"][str(HELPER)] != spec["files"][str(HELPER)]):
        raise ValueError("census_pin")
    access.readable.add(CATALOG.absolute())
    catalog = parse(read(CATALOG, selection["catalog_sha256"]))
    data["counts"] = evaluate(catalog, census, selection)


def run(phase, pin, previous):
    now = datetime.now(UTC)
    end = admit(phase, now)
    if not (
        sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
        and os.getpriority(os.PRIO_PROCESS, 0) == 19
        and Path(__file__).absolute() == Path("scripts/decode_d18_launch.py").absolute()
        and not any(k.startswith("DYLD_") and v for k, v in os.environ.items())
        and re.fullmatch("[0-9a-f]{64}", pin)
        and (previous is None if phase == "synthetic" else re.fullmatch("[0-9a-f]{64}", previous or ""))
    ):
        raise ValueError("launch")
    attempt = ROOT / f"{phase}.attempt.json"
    result = ROOT / f"{phase}.result.json"
    if attempt.exists() or result.exists():
        raise FileExistsError("spent")
    os.umask(0o077)
    access = Access(phase)
    sys.addaudithook(access)
    data = {"phase": phase, "start": now.isoformat(), "registration_sha256": pin, "prior_sha256": previous}
    data["attempt_sha256"] = save(attempt, data)
    data.update(passed=False, guard={}, step="pins")
    guard = None
    try:
        spec = parse(locked(SPEC, pin))
        files = spec["files"]
        if (spec["id"] != "D18-META" or spec["slots"] != SLOTS
                or set(files) != {str(p) for p in SOURCES | {PROPOSAL, VECTORS}}):
            raise ValueError("registration")
        blobs = {p: locked(p, files[str(p)]) for p in SOURCES}
        sys.meta_path.insert(0, PinnedSources(blobs))
        from scripts.decode_d18_guard import LIMITS, Guard, Mac

        if spec["guard"] != LIMITS:
            raise ValueError("guard")
        data["step"] = "preflight"
        guard = Guard(Mac(), end, data["guard"])
        guard.start()
        data["step"] = phase
        proposal = parse(locked(PROPOSAL, files[str(PROPOSAL)]))
        locked(VECTORS, files[str(VECTORS)])
        if phase == "synthetic":
            synthetic(data)
        else:
            metadata(data, access, spec, proposal)
        guard.sample()
        if access.catalog_opens != int(phase == "metadata"):
            raise ValueError("catalog_scope")
        data["passed"] = True
    except BaseException as error:
        frame = error.__traceback__
        while frame.tb_next:
            frame = frame.tb_next
        data["stop"] = {"error": type(error).__name__, "line": frame.tb_lineno, "function": frame.tb_frame.f_code.co_name}
        if type(error).__name__ == "Halt":
            data["stop"]["guard"] = str(error)
        data["passed"] = False
    finally:
        if guard is not None:
            guard.stop()
        data.update(catalog_opens=access.catalog_opens, end=datetime.now(UTC).isoformat())
        digest = save(result, data)
        print(json.dumps({"result_sha256": digest, **data}, sort_keys=True))
    return 0 if data["passed"] else 75


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ("--go-synthetic", "--go-metadata"):
        raise SystemExit(64)
    raise SystemExit(run(sys.argv[1].removeprefix("--go-"), sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None))

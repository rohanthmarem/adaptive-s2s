import hashlib
import json
import os
import re
import resource
import signal
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path("out/reasoning_readback")
PUBLIC = Path("experiments/reasoning")
PLAN = PUBLIC / "readback_plan.json"
PLAN_SHA = "35f726004a241cfcddbe114b71fc1648ee942dda15f2f5bd1e15cef17449e8ed"
STAGES = ("census", "prepare", "leakage", "teacher")
COMMON = ("scripts/reasoning_readback.py", "scripts/reasoning_readback_lock.py")
CAP_MIB = {"census": 192, "prepare": 512, "leakage": 384, "teacher": 6144}
ARCHIVES = {"json": 2, "alignment": 16, "audio": 1024}


class Stop(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Stop(reason)


def now():
    return datetime.now(UTC).isoformat()


def single_thread():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS",
                "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(TOKENIZERS_PARALLELISM="false", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DISABLE_TELEMETRY="1")


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


@contextmanager
def limits(stage, until):
    deadline = None if until is None else time.monotonic() + until - time.time()

    def check(*_):
        require(peak() <= CAP_MIB[stage] * 2**20, "memory_limit")
        if deadline is not None:
            require(time.monotonic() < deadline and time.time() < until, "deadline")

    check()
    old = signal.signal(signal.SIGALRM, check)
    signal.setitimer(signal.ITIMER_REAL, 0.2, 0.2)
    try:
        yield
        check()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def local(path):
    require(not path.is_absolute() and ".." not in path.parts and
            path.resolve() == Path.cwd() / path, "redirected_path")
    return path


def unique(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate_json_field")
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def pin(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def rank(domain, *values):
    return pin(["P100", domain, *values])


def sha(path):
    with local(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(path, payload):
    local(path).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw = encoded(payload)
    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(raw).hexdigest()


def committed(path, digest=None):
    local(path)
    raw = subprocess.check_output(["git", "show", "HEAD:" + path.as_posix()],
                                  stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    actual = hashlib.sha256(raw).hexdigest()
    require((digest is None or actual == digest) and raw == path.read_bytes(), "pin_mismatch")
    return raw


def receipt(stage):
    return PUBLIC / f"readback_{stage}.json"


def sources(stage):
    path = PUBLIC / f"readback_{stage}_sources.json"
    raw = committed(path)
    table = decode(raw)
    expected = set(COMMON) | {f"scripts/reasoning_readback_{stage}.py",
                              f"tests/test_reasoning_readback_{stage}.py"}
    require(isinstance(table, dict) and expected <= table.keys(), "source_coverage")
    for name, digest in table.items():
        require(re.fullmatch(r"(?:scripts/reasoning_readback\w*|tests/test_reasoning_readback\w*|"
                             r"src/inkling_duplex/apple_generation)\.py", name)
                and re.fullmatch(r"[0-9a-f]{64}", digest), "source_scope")
        committed(Path(name), digest)
    return hashlib.sha256(raw).hexdigest()


def chain(stage):
    plan = decode(committed(PLAN, PLAN_SHA))
    previous = PLAN_SHA
    reports = {}
    for name in STAGES:
        bindings = {"study": "P100", "stage": name, "plan": PLAN_SHA,
                    "sources": sources(name), "previous": previous}
        if name == stage:
            return plan, bindings, reports
        raw = committed(receipt(name))
        report = decode(raw)
        require(all(report[key] == value for key, value in bindings.items()) and report["pass"] is True
                and report["metrics"]["pass"] is True, "prerequisite_failed")
        reports[name] = report["metrics"]
        previous = hashlib.sha256(raw).hexdigest()
    raise Stop("unknown_stage")


def entry_name(kind):
    require(kind in ARCHIVES, "archive_kind")
    return f"lombardgrid_{kind}.zip"


def members(zipped, kind):
    infos = zipped.infolist()
    require(0 < len(infos) <= 20000 and sum(x.file_size for x in infos) <=
            ARCHIVES[kind] * 8 * 2**20, "archive_bounds")
    result = {}
    seen = set()
    for item in infos:
        path = PurePosixPath(item.filename)
        key = path.as_posix().casefold()
        require(path.parts and not path.is_absolute() and ".." not in path.parts
                and "\\" not in item.filename and key not in seen and item.flag_bits & 1 == 0
                and stat.S_IFMT(item.external_attr >> 16) in (0, stat.S_IFDIR, stat.S_IFREG),
                "archive_member")
        seen.add(key)
        if item.is_dir() or any(p.startswith(".") or p == "__MACOSX" for p in path.parts):
            continue
        require(item.file_size <= (16 if kind == "json" else 8) * 2**20, "member_size")
        result[path] = item
    require(result, "empty_archive")
    return result


@contextmanager
def archive(plan, kind, expected=None):
    name = entry_name(kind)
    path = local(ROOT / "release" / name)
    require(path.is_file() and 0 < path.stat().st_size <= ARCHIVES[kind] * 2**20, "archive_file")
    with path.open("rb") as f:
        before = os.fstat(f.fileno())
        md5 = hashlib.md5(usedforsecurity=False)
        proof = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            md5.update(chunk)
            proof.update(chunk)
        stamp = {"bytes": before.st_size, "sha256": proof.hexdigest(), "md5": md5.hexdigest()}
        require(stamp["md5"] == plan["sources"]["md5"][name] and
                (expected is None or expected == stamp), "archive_digest")
        f.seek(0)
        with ZipFile(f) as zipped:
            yield stamp, zipped, members(zipped, kind)
        for after in (os.fstat(f.fileno()), path.stat()):
            require((before.st_dev, before.st_ino, before.st_size, before.st_ctime_ns) ==
                    (after.st_dev, after.st_ino, after.st_size, after.st_ctime_ns), "archive_changed")


def run(stage, until=None):
    require(stage in STAGES, "unknown_stage")
    single_thread()
    target = local(receipt(stage))
    attempt = local(ROOT / f"{stage}.started.json")
    require(not target.exists() and not attempt.exists(), "stage_already_attempted")
    plan, bindings, history = chain(stage)
    started = time.monotonic()
    result = {**bindings, "start": now(), "pass": False}
    result["attempt"] = seal(attempt, result)
    try:
        with limits(stage, until):
            module = import_module(f"scripts.reasoning_readback_{stage}")
            require(Path(module.__file__).resolve() == Path.cwd() / f"scripts/reasoning_readback_{stage}.py",
                    "stage_source")
            metrics = module.evaluate(plan, history)
            require(chain(stage) == (plan, bindings, history), "source_or_receipt_changed")
        result.update(metrics=metrics, **{"pass": metrics["pass"] is True})
    except Exception as error:
        reason = str(error) if isinstance(error, Stop) else ""
        result["stop"] = reason if re.fullmatch(r"[a-z0-9_]{1,64}", reason) else type(error).__name__
    result.update(end=now(), elapsed_s=time.monotonic() - started, peak_rss_bytes=peak())
    seal(target, result)
    return result

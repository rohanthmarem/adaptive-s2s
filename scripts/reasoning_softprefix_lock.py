import ast
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


ROOT = Path("out/reasoning/softprefix")
RECORDS = Path("experiments/reasoning")
PREVIOUS = Path("experiments/encoder_v6")
PLAN_SHA = "881de86f2476e686a3711ddc6c208e392117c162b99f0949d3538116fa04a47c"
CHAIN = ("sources", "owner", "audit", "inputs", "preview", "predictions", "verified", "result")
SOURCE_FILES = (
    "src/inkling_duplex/reasoning_softprefix.py",
    "scripts/reasoning_softprefix_owner.py",
    "scripts/reasoning_softprefix_lock.py",
    "scripts/reasoning_softprefix_data.py",
    "scripts/reasoning_softprefix_gpu.py",
    "scripts/reasoning_softprefix.py",
    "scripts/reasoning_softprefix_score.py",
    "tests/test_reasoning_softprefix.py",
    "tests/test_reasoning_softprefix_study.py",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def now():
    return datetime.now(UTC).isoformat()


def one_thread():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS",
                "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


@contextmanager
def host_guard(until=None):
    deadline = time.monotonic() + until - time.time() if until else None

    def check(*args):
        if peak() > 5 * 1024**3:
            raise MemoryError("P97 host RSS exceeded 5 GiB")
        if until and (time.time() >= until or time.monotonic() >= deadline):
            raise TimeoutError("P97 host interval ended")

    check()
    prior = signal.signal(signal.SIGALRM, check)
    signal.setitimer(signal.ITIMER_REAL, 0.25, 0.25)
    try:
        yield
        check()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def fingerprint(data):
    return hashlib.sha256(encoded(data)).hexdigest()


def require_local(path):
    require(not path.is_absolute() and ".." not in path.parts and path.resolve() == Path.cwd() / path,
            "Expected a local nonredirected path")


def write(path, data):
    require_local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(encoded(data))


def committed(path, expected=None):
    require_local(path)
    raw = subprocess.check_output(["git", "show", "HEAD:" + path.as_posix()],
                                  stdin=subprocess.DEVNULL, timeout=10)
    sha = hashlib.sha256(raw).hexdigest()
    require(raw == path.read_bytes() and (expected is None or sha == expected),
            f"Commit or restore the pinned source {path}")
    return sha


def record(name):
    require(name in (*CHAIN, "plan"), "Unknown study receipt")
    return RECORDS / f"softprefix_{name}.json"


def plan():
    committed(record("plan"), PLAN_SHA)
    return json.loads(record("plan").read_bytes())


def references():
    cfg = plan()
    result = {}
    for name in ("reply_plan", "reply_inputs", "wf_stream_plan", "wf_stream_test"):
        path = PREVIOUS / f"{name}.json"
        committed(path, cfg["sources"][name])
        result[name] = json.loads(path.read_bytes())
    require(result["reply_inputs"]["design"] == cfg["sources"]["reply_plan"]
            and result["reply_plan"]["sources"]["sha256"] == cfg["sources"]["cohort_sha256"]
            and result["reply_plan"]["sources"]["scenario_revision"] == cfg["sources"]["scenario_revision"]
            and result["reply_inputs"]["stops"] == cfg["model"]["stops"]
            and result["wf_stream_test"]["inputs"]["plan"] == cfg["sources"]["wf_stream_plan"],
            "Incompatible earlier reply or listener plan")
    return result


def sources():
    path = record("sources")
    anchor = committed(path)
    data = json.loads(path.read_bytes())
    require(data["plan"] == PLAN_SHA and set(SOURCE_FILES) <= set(data["files"]),
            "Incomplete source registration")
    for name, sha in data["files"].items():
        path = Path(name)
        require_local(path)
        require(name == path.as_posix() and path.parts[0] in {"scripts", "src", "tests", "experiments"}
                and path.suffix in {".py", ".json"} and digest(path) == sha, "Changed source dependency")
    files = list(data["files"])
    names = subprocess.check_output(["git", "ls-tree", "--name-only", "-z", "HEAD", "--", *files],
                                    stdin=subprocess.DEVNULL, timeout=10)
    require(set(names.decode().strip("\0").split("\0")) == set(files), "Uncommitted source dependency")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *files],
                   stdin=subprocess.DEVNULL, check=True, timeout=10)
    return anchor


def previous(stage):
    require(stage in CHAIN[1:], "Invalid receipt stage")
    return CHAIN[CHAIN.index(stage) - 1]


def read(stage):
    require(stage in CHAIN[1:], "Unknown study stage")
    anchor = sources()
    prior = anchor
    for key in CHAIN[1:CHAIN.index(stage) + 1]:
        path = record(key)
        current = committed(path)
        data = json.loads(path.read_bytes())
        require(data["stage"] == key and data["sources"] == anchor and data["plan"] == PLAN_SHA
                and data["prior"] == prior, "Broken experiment receipt chain")
        prior = current
    return data["result"]


def publish(stage, body):
    prior = previous(stage)
    if prior != "sources":
        read(prior)
    data = {"stage": stage, "plan": PLAN_SHA, "sources": sources(),
            "prior": committed(record(prior)), "utc": now(), "result": body}
    write(record(stage), data)
    print(stage, digest(record(stage)), flush=True)


def literal(revision, path, name):
    raw = subprocess.check_output(["git", "show", revision + ":" + path],
                                  stdin=subprocess.DEVNULL, timeout=10)
    items = []
    for node in ast.parse(raw).body:
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.Assign):
            targets = node.targets
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            items.append(ast.literal_eval(node.value))
    require(len(items) == 1, "Ambiguous historical source literal")
    return items[0]

import base64
import fcntl
import hashlib
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from copy import copy
from datetime import datetime, timezone
from pathlib import Path


PUBLIC = Path("experiments/reasoning")
ROOT = Path("out/reasoning/gain")
MAX_RSS = 5120 * 1024 ** 2
ZERO = "0" * 64


def check(condition, name):
    if not condition:
        raise ValueError(name)


def _array(obj):
    import numpy as np

    if type(obj) is not np.ndarray or obj.dtype.kind not in "iufb" or not np.isfinite(obj).all():
        raise ValueError("Invalid private array")
    return {
        "_base64": base64.b64encode(obj.tobytes()).decode("ascii"),
        "shape": list(obj.shape), "dtype": obj.dtype.str,
    }


def _restore(obj):
    if "_base64" not in obj:
        return obj
    import numpy as np

    dtype = np.dtype(obj["dtype"])
    check(dtype.kind in "iufb", "Array dtype")
    result = np.frombuffer(base64.b64decode(obj["_base64"], validate=True), dtype).reshape(obj["shape"])
    check(np.isfinite(result).all(), "Array finiteness")
    return result


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_array
    ).encode("ascii")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(encode(value))


def read(path):
    check(path.is_file() and path.resolve() == path.absolute(), "Expected a local plain file")
    return path.read_bytes()


def save(path, raw):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(path.parent.resolve() == path.parent.absolute(), "Redirected parent")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def deadline(value):
    check(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value), "Supply a UTC deadline")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def reserve_seconds(left, budget):
    value = math.floor(min(left, budget, 1800))
    check(value >= 5, "Insufficient wall budget")
    return value


class WindowEnd(TimeoutError):
    pass


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def check_memory():
    if rss() > MAX_RSS:
        raise MemoryError("P86 RSS limit")


class Guard:
    def __init__(self, until):
        self.until = until
        self.start = time.monotonic()
        self.remaining = until - time.time()

    def left(self):
        return min(self.until - time.time(), self.remaining - (time.monotonic() - self.start))

    def __call__(self):
        check_memory()
        if self.left() <= 0:
            raise WindowEnd()

    def _expiry(self, *args):
        raise WindowEnd()

    @contextmanager
    def bounded(self, seconds):
        old = signal.signal(signal.SIGALRM, self._expiry)
        self.remaining = min(self.remaining, seconds)
        try:
            self()
            signal.setitimer(signal.ITIMER_REAL, max(self.left(), 0.001))
            yield self
            self()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


@contextmanager
def exclusive():
    check(sys.platform == "darwin", "Local macOS only")
    os.umask(0o077)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(ROOT.resolve() == ROOT.absolute() and ROOT.stat().st_mode & 0o077 == 0, "Private root")
    with (ROOT / ".lock").open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def receipt(stage):
    return PUBLIC / f"gain_{stage}.json"


def committed(path):
    raw = read(path)
    previous = subprocess.check_output(
        ["git", "show", "HEAD:" + str(path)], stdin=subprocess.DEVNULL, timeout=8
    )
    check(raw == previous, "Uncommitted P86 proof")
    return raw


def _blob(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def contract():
    raw = committed(receipt("plan"))
    plan = json.loads(raw)
    lock = committed(receipt("sources"))
    sources = json.loads(lock)
    check(sources["plan_sha256"] == sha(raw) and plan["study"] == "P86", "Different registration")
    check(set(sources["files"]) == set(plan["sources"]), "Unpinned P86 source")
    wanted = plan["git_blobs"] | sources["files"] | sources["dependencies"]
    check(
        len(wanted) == len(plan["git_blobs"]) + len(sources["files"]) + len(sources["dependencies"]),
        "Duplicate dependency",
    )
    output = subprocess.check_output(
        ["git", "ls-tree", "-r", "HEAD", "--", *sorted(wanted)], stdin=subprocess.DEVNULL, timeout=8
    )
    files = {}
    for line in output.decode().splitlines():
        header, path = line.split("\t")
        files[path] = header.split()[-1]
    check(files == wanted, "Changed Git dependency")
    for name, expected in wanted.items():
        check(_blob(read(Path(name))) == expected, f"Changed source {name}")
    return plan, sha(lock)


class Journal:
    def __init__(self, root, binding, limit):
        self.root = root
        self.binding = binding
        self.limit = limit
        self.head = ZERO
        self.samples = []
        self.events = 0
        self.seconds = 0
        self.peak = 0
        self.pending = 0
        self.interruptions = 0
        self.state = "partial"
        if root.exists():
            check(root.resolve() == root.absolute(), "Linked private journal")
            names = sorted(x.name for x in root.iterdir() if not x.name.startswith(".pending-"))
            for i, name in enumerate(names):
                check(name == f"{i:06}.json", "Unexpected journal entry")
                row = self._load(root / name)
                self._apply(row)

    @property
    def count(self):
        return len(self.samples)

    def _load(self, path):
        raw = read(path)
        row = json.loads(raw)
        check(encode(row) == raw and digest(row["data"]) == row["sha256"], "Damaged journal")
        return row

    def _apply(self, row):
        event = row["data"]
        check(
            event["binding"] == self.binding and event["index"] == self.events
            and event["previous"] == self.head and event["limit"] == self.limit
            and self.state == "partial", "Journal scope, order or terminal state",
        )
        kind = event["type"]
        if kind == "begin":
            n = event["reserve"]
            check(type(n) is int and 5 <= n <= 1800, "Invalid reservation")
            self.interruptions += int(self.pending > 0)
            self.pending = n
            self.seconds += n
        elif kind == "block":
            check(self.pending and event["item"] == self.count < self.limit, "Out-of-order block")
            self.samples.append((self.events, row["sha256"]))
        elif kind == "close":
            actual, peak, outcome = event["seconds"], event["rss"], event["outcome"]
            check(
                self.pending and type(actual) is int and 0 <= actual <= self.pending
                and outcome in ("partial", "complete", "failed") and type(peak) is int and peak >= 0
                and (outcome != "complete" or self.count == self.limit)
                and (outcome == "failed" or peak <= MAX_RSS), "Invalid closure",
            )
            self.seconds += actual - self.pending
            self.pending = 0
            self.peak = max(self.peak, peak)
            self.state = outcome
        else:
            raise ValueError("Unknown journal operation")
        self.events += 1
        self.head = row["sha256"]

    def _append(self, kind, **fields):
        event = {
            "binding": self.binding, "type": kind, "previous": self.head,
            "index": self.events, "limit": self.limit, "utc": timestamp(), **fields,
        }
        row = {"data": event, "sha256": digest(event)}
        path = self.root / f"{self.events:06}.json"
        raw = encode(row)
        candidate = copy(self)
        candidate.samples = self.samples.copy()
        candidate._apply(row)
        save(path, raw)
        self.__dict__.update(vars(candidate))

    def begin(self, seconds):
        self._append("begin", reserve=seconds, pid=os.getpid())

    def put(self, payload):
        self._append("block", item=self.count, result=payload)

    def close(self, outcome, seconds, peak):
        self._append("close", outcome=outcome, seconds=seconds, rss=peak)

    def read(self, index):
        check(0 <= index < self.count, "Unsealed block")
        offset, expected = self.samples[index]
        row = self._load(self.root / f"{offset:06}.json")
        check(row["sha256"] == expected, "Changed journal block")
        return json.loads(encode(row["data"]["result"]), object_hook=_restore)

    def all(self):
        return [self.read(i) for i in range(self.count)]

    def summary(self):
        return {
            "head": self.head, "count": self.count, "events": self.events,
            "seconds": self.seconds, "rss_peak_bytes": self.peak,
            "interrupted_reservations": self.interruptions, "state": self.state,
        }

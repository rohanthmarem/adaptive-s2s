from __future__ import annotations

from pathlib import Path

from scripts.decode_d51 import protocol as d51
from scripts.decode_d55 import NS, PERIOD, RATE, TICK, digest, pin, require, sha
from scripts.decode_d56.contract import GUARD, ROOT, committed, raw, read, save

SOURCE = Path("scripts/decode_d57")
PLAN = Path("experiments/decode/d57/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
PROTOCOL_SHA = "7778b645626727dfdc5ca755d7254acacb04e7140e5b5a13f2f1720dbe788109"
OUTPUT = ROOT / "out/decode/d57"
RESULT = PLAN.with_name("result.json")
STAGES = ("synthetic", "primary", "stress", "export", "verify")
CAPACITIES = {"primary": 4, "stress": 1}
ARMS = ("wait", "listen")
ORDER = tuple((slot, arm) for slot in range(4) for arm in (ARMS if slot in (0, 3) else ARMS[::-1]))


def protocol():
    require(digest(PROTOCOL) == PROTOCOL_SHA, "D57 protocol")
    return read(PROTOCOL)


def cohort():
    spec = protocol()["input"]
    fixed = d51()
    rows = fixed["qualification"]["ordered"]
    sizes = [r["stop"] - r["start"] for r in rows]
    require(fixed["source"] == spec["source"] and len(rows) == 4 and sizes == spec["samples"]
            and all(r["kind"] == "long" and 0 <= r["start"] < r["stop"] for r in rows)
            and all(len({r[k] for r in rows}) == 4 for k in ("team", "meeting", "id", "pcm"))
            and [n % TICK for n in sizes] == spec["tail"] and sum(sizes) == 504800
            and sum((n - 1) // TICK for n in sizes) == 392, "exposed development clips")
    return rows


def registration():
    require(Path.cwd() == ROOT and OUTPUT.resolve() == OUTPUT, "workspace")
    payload = committed(PLAN)
    plan = read(PLAN)
    spec = protocol()
    require(plan["study"] == spec["study"] == "D57" and plan["protocol_sha256"] == PROTOCOL_SHA
            and spec["order"] == list(map(list, ORDER)) and spec["permits"] == CAPACITIES
            and spec["stages"] == list(STAGES) and plan["limits"] == spec["limits"]
            and spec["architecture"]["ring_bytes"] == {k: (v + 1) * TICK * 4 for k, v in CAPACITIES.items()},
            "registered design")
    sources = plan["sources"]
    for pattern in ("tests/test_decode_d57*.py", "scripts/decode_d57/*.py"):
        require({str(p) for p in Path().glob(pattern)} == {k for k in sources if Path(k).match(pattern)},
                "source coverage")
    require(str(GUARD) in sources and all(sources[k] == v for k, v in spec["prior"].items()), "pins")
    for name, expected in sources.items():
        path = Path(name)
        require(path.resolve(strict=True) == ROOT / path and digest(path) == expected, "source changed " + name)
    cohort()
    return sha(payload)

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, process_time

from . import clocks, metadata
from .guard import Guard

ROOT = Path("experiments/decode/live_asr/gamma/encoder_cache_screen")
PROTOCOL = ROOT / "protocol.json"
ATTEMPT = ROOT / "attempt.json"
RESULT = ROOT / "result.json"


def freeze(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")


def stamp():
    return datetime.now(UTC).isoformat()


def run():
    start = monotonic()
    cpu = process_time()
    spec = json.loads(PROTOCOL.read_bytes())
    left, right = map(datetime.fromisoformat, spec["utc"])
    if (
        not left <= datetime.now(UTC) < right or len(sys.argv) != 1 or os.nice(0) < 19
        or not sys.flags.no_site or not sys.dont_write_bytecode or RESULT.exists()
    ):
        raise SystemExit("Expected one single-threaded registered invocation")
    registration = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    freeze(ATTEMPT, {"utc": stamp(), "protocol_sha256": registration})
    data = {"protocol_sha256": registration, "guard": {}, "graph": {}, "clocks": {}, "eligible": None}
    try:
        guard = Guard(spec["guard"], right, data["guard"])
        guard.preflight()
        for entry, digest in spec["source_sha256"].items():
            path = Path(entry)
            if not path.is_relative_to("scripts") or path.suffix != ".py" or path.is_symlink():
                raise ValueError("unexpected_source")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("changed_source")
        guard.check()
        manifest = Path(spec["manifest"]).read_bytes()
        if (
            hashlib.sha256(manifest).hexdigest() != spec["manifest_sha256"]
            or json.loads(manifest)["model"]["encoder.ort"] != spec["graph_declared_sha256"]
        ):
            raise ValueError("changed_pin_manifest")
        reason = metadata.inspect(spec, data["graph"], guard.check)
        guard.check()
        if not reason:
            reason = clocks.screen(spec, data["clocks"], guard.check)
        guard.check()
        data.update(eligible=reason is None, stop=reason)
    except BaseException as error:
        trace = error.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        data.update(
            stop=str(error) if type(error) in (SystemExit, ValueError) else type(error).__name__,
            interrupted=True, location=[Path(trace.tb_frame.f_code.co_filename).name, trace.tb_lineno],
        )
        raise
    finally:
        data.update(utc=stamp(), wall_s=monotonic() - start, cpu_s=process_time() - cpu)
        freeze(RESULT, data)
        print(data["stop"] or "screen_passed", data["utc"], flush=True)


if __name__ == "__main__":
    run()

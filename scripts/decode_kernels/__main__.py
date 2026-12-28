from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, process_time

from . import analysis, isa
from .host import Watch

ROOT = Path("experiments/decode/kernels")
BUILD = Path("out/decode/kernels/k1")
PROTOCOL = ROOT / "protocol.json"
RUNTIME = Path("out/decode/live_asr_pinned_55b601ea/api/moonshine_voice/libonnxruntime.1.23.2.dylib")


def now():
    return datetime.now(UTC)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(name, obj):
    with (ROOT / name).open("x") as stream:
        json.dump(obj, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def cli(shape):
    return " ".join(str(int(shape[name])) for name in ("m", "k", "n", "dq", "channels", "bias"))


def run():
    start, cpu = monotonic(), process_time()
    if (
        len(sys.argv) != 2 or not sys.flags.no_site or not sys.dont_write_bytecode or sys.platform != "darwin"
        or os.getpriority(os.PRIO_PROCESS, 0) != 19 or os.environ.get("PYTHONPATH") != "scripts"
        or any(os.environ.get(k) for k in ("DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH"))
        or digest(PROTOCOL) != sys.argv[1] or (ROOT / "result.json").exists()
    ):
        raise SystemExit("invalid_launch")
    spec = json.loads(PROTOCOL.read_bytes())
    left, right = map(datetime.fromisoformat, spec["utc"])
    if not left <= now() < right:
        raise SystemExit("not_in_slot")
    data = {"start": now().isoformat(), "protocol_sha256": sys.argv[1]}
    freeze("attempt.json", data)
    data.update(guard={}, eligible=None, stage="preflight")
    pending = None
    try:
        watch = Watch(spec, right, data["guard"])
        watch.check()
        for name, expected in spec["source_sha256"].items():
            if digest(name) != expected:
                raise SystemExit("changed_source_" + Path(name).name)
        if shutil.which("colab-pool") != spec["colab_pool"] or digest(spec["colab_pool"]) != spec["status_sha256"]:
            raise SystemExit("status_source_changed")
        watch.preflight()
        data["stage"] = "runtime_check"
        if RUNTIME.is_symlink() or digest(RUNTIME) != spec["runtime_sha256"]:
            raise SystemExit("runtime_changed")
        watch.check()
        data["stage"] = "tests"
        _, errors = watch.capture("tests", [sys.executable, "-B", "-S", "tests/test_decode_kernels.py"], 20)
        matched = re.search(r"Ran (\d+) tests? in ", errors)
        if not matched or not errors.rstrip().endswith("OK") or int(matched[1]) != spec["tests"]:
            raise SystemExit("incomplete_tests")
        data["tests"] = int(matched[1])
        BUILD.mkdir(exist_ok=False, parents=True)
        data["objects"] = {}
        for stage in ("sme", "compile", "link"):
            data["stage"] = stage
            command = spec["build"][stage]
            _, errors = watch.capture(stage, command, 110)
            obj = Path(command[-1])
            if obj.parent != BUILD or obj.is_symlink() or not obj.is_file():
                raise SystemExit("build_path")
            data["objects"][stage] = {"sha256": digest(obj), "warnings": errors.count("warning:")}
        pilot = BUILD / "pilot"
        data["stage"] = "isa"
        data["static_opcodes"] = {
            "pilot": isa.inspect(pilot, watch.check), "ort": isa.inspect(RUNTIME, watch.check),
        }
        codes = data["static_opcodes"]["pilot"]
        if not codes["umopa"] or not codes["udot"]:
            raise SystemExit("missing_kernel_instructions")
        watch.verify_remote("ps_final")
        watch.check()
        data["stage"] = "pilot"
        shapes = spec["shapes"]
        command = [str(pilot), str(RUNTIME.resolve(strict=True)), *map(cli, shapes)]
        output, errors = watch.capture("pilot", command, 360)
        data["stage"] = "aggregate"
        data["diagnostics"] = len(errors.splitlines())
        data["evidence"] = {}
        records = analysis.parse(output, shapes, data["evidence"])
        data.update(analysis.compare(shapes, records, spec))
        watch.check()
        data["stage"] = "finished"
    except BaseException as exc:
        data["eligible"] = None
        data["interrupted"] = True
        data["stop"] = str(exc)[:250] if isinstance(exc, (ValueError, SystemExit, OSError)) else type(exc).__name__
        pending = exc
    finally:
        data.update(end=now().isoformat(), wall_s=monotonic() - start, parent_cpu_s=process_time() - cpu)
        freeze("result.json", data)
        print("outcome", {k: data.get(k) for k in ("stage", "stop", "eligible", "failed", "end", "wall_s")})
        print("guard", {k: data["guard"].get(k) for k in (
            "combined_peak_bytes", "min_free_inactive_gib", "min_file_backed_gib", "min_free_swap_mib",
            "max_pressure", "thermal_max", "initial_swapouts", "swapouts", "growth_mib",
        )})
        if "tables" in data:
            for row in data["tables"]:
                print("scenario", row["control"], row["mirror"], row["charged_cpu_saving"],
                      "worst_fixed", row["worst_fixed_rows_saving"],
                      {k: (r["charged_cpu_ratio"], r["weighted_p95_ratio"]) for k, r in row["phases"].items()})
            print("sampled", data["unweighted_shape_costs"])
            print("storage", data["storage"])
            print("exact", data["evidence"]["edge_inputs"], data["evidence"]["fixtures"])
            print("samples", data["evidence"]["timed_calls"], data["evidence"]["process_to_thread"])
            print("threads", data["evidence"]["max_threads"], data["evidence"]["max_running"])
            print("SME", data["evidence"]["features"], data["evidence"]["sme"])
        print("tests", data.get("tests"), "process_cpu_s", {
            k: row.get("children_cpu_s") for k, row in data["guard"].get("processes", {}).items()
        })
        if "static_opcodes" in data:
            print("instructions", data["static_opcodes"])
        if pending is not None:
            print("failed process", data["guard"].get("processes", {}).get(data["stage"], {}))
        print("receipt", digest(ROOT / "result.json"), flush=True)
    if pending is not None:
        raise pending


if __name__ == "__main__":
    run()

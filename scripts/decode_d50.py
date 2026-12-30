from __future__ import annotations

import argparse
import os
import resource
import signal
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from scripts import decode_d49 as tiles
from scripts import decode_d50_seal as seal
from scripts.decode_d49 import measured_voice as instrument
from scripts.decode_d50_native import Meter
from scripts.reasoning_audio_repair.common import ROOT, encoded, require, sha, write_once


def measured_voice(base, meter, trace):
    class Voice(instrument(base, meter, trace)):
        def _create_model(self):
            variant = trace["variant"]
            folder = seal.BUILD if variant == "tiles" else seal.CONTROL
            require(self.cpu_bundle == folder and self.model_path == seal.CONTROL / seal.GRAPH
                    and "graph_sha256" not in trace, "session_route")
            self.model_path = folder / seal.GRAPH
            trace["graph_sha256"] = seal.GRAPHS[variant]
            start, cpu = perf_counter_ns(), process_time_ns()
            try:
                return super()._create_model()
            finally:
                trace["session_ns"] = perf_counter_ns() - start
                trace["session_cpu_ns"] = process_time_ns() - cpu

    return Voice


def run(path, folder, report, admitted):
    from scripts.reasoning_audio_repair.slim_pilot import bind

    require(tiles.measured_voice is instrument and tiles.seal is seal.tiles, "changed_worker")
    with (bind(tiles, "seal", seal), bind(tiles, "Meter", Meter), bind(tiles, "measured_voice", measured_voice),
          bind(seal, "registration", partial(seal.registration, report=report))):
        tiles.run(path, folder, report, admitted)


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--file", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    path = args.file.expanduser().resolve(strict=True)
    out = args.out.expanduser().absolute()
    require(out == seal.OUTPUT / "pace" and out.resolve() == out, "d50_output")
    require(os.environ.get("MLX_ENABLE_TF32") == "0" and "mlx" not in sys.modules, "fresh_precision")
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    from guard_spoken_reasoning import environment, preflight

    from scripts.local_gpu import acquire_gpu

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {
        "study": "D50", "status": "stopped", "playback": False, "external_guard_required": True,
        "memory": {}, "runs": [], "promotion": False, "live_latency_claim": False, "quality_claim": False,
        "protocol_sha256": seal.PROTOCOL_SHA, "d48_sha256": seal.PRIOR_SHA,
        "d49_sha256": seal.CONTEXT_SHA, "MLX_ENABLE_TF32": "0",
    }

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    start = perf_counter_ns()
    try:
        preflight()
        os.environ.update(environment())
        with acquire_gpu("D50 fused speech rows"), TemporaryDirectory(dir=out) as tmp:
            admitted = perf_counter_ns()
            report["preflight_ns"] = admitted - start
            folder = Path(tmp) / "replies"
            folder.mkdir(mode=0o700)
            run(path, folder, report, admitted)
            folder.rename(out / "replies")
        report["status"] = "matched"
    except BaseException as exc:
        report["error"] = type(exc).__name__
        frame = exc.__traceback__
        report["failure_lines"] = []
        while frame:
            name = Path(frame.tb_frame.f_code.co_filename).name
            if name.startswith(("decode_d4", "decode_d50")) or name == "sentence_preview.py":
                report["failure_lines"].append([name, frame.tb_lineno])
            frame = frame.tb_next
        raise SystemExit("D50 stopped") from None
    finally:
        signal.signal(signal.SIGTERM, previous)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        report["wall_ns"] = perf_counter_ns() - start
        report["process_cpu_ns"] = process_time_ns()
        report["children_cpu_ns"] = round((children.ru_utime + children.ru_stime) * 1e9)
        receipt = encoded(report) + b"\n"
        write_once(out / "model.json", receipt)
    print(encoded({"status": report["status"], "sha256": sha(receipt), "wall_ns": report["wall_ns"]}).decode())


if __name__ == "__main__":
    main()

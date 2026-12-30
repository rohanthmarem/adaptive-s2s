from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import time
from contextlib import contextmanager

CLOCK = time.perf_counter()
THREADS = (
    "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)
if __name__ == "__main__":
    for key in THREADS:
        os.environ[key] = "1"

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from adaptive_s2s import crosswave, crosswave_stream
from scripts import v6_crosswave_persian_audio as audio
from scripts import v6_crosswave_stream_export as ref
from scripts import v6_crosswave_stream_trace as trace
from scripts.v6_cache import digest
from scripts.v6_polyglot_parity import native_cpu
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once
from scripts.v6_tone_listen import Reader

MAX_RSS = 3545 * 2**20
OFFICIAL = ref.bank.portable.ROOT.parent / "official"


def peak():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not 0 < value <= MAX_RSS:
        raise MemoryError("D44 process peak outside 3545 MiB guard")
    return value


def runtime():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("Expected native Apple Silicon")
    cpu = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3
    ).strip()
    if cpu != "Apple M5" or any(os.environ.get(k) != "1" for k in THREADS):
        raise ValueError("D44 needs the one-thread M5 environment before imports")
    native_cpu()
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    if (
        torch.get_num_interop_threads() != 1 or torch.is_autocast_enabled("cpu")
        or torch.get_default_dtype() != torch.float32
    ):
        raise ValueError("Expected one CPU worker, native FP32 and no autocast")
    peak()
    return {"cpu": cpu, "threads": torch.get_num_threads(), "os": platform.mac_ver()[0]}


def build():
    portable = ref.bank.portable
    head = ref.reader()
    fit = committed(portable.train.FIT)["training"]
    adapter = portable.train.frozen()
    anchor = ref.base.pool.existing.previous.seal.load_encoder("wide_delta")
    peak()
    stem, context = audio.load(OFFICIAL, adapter, fit["adapter"])
    speech = crosswave.Speech(stem, context)
    if (
        speech.context.shape != crosswave.Geometry()
        or sum(p.numel() for p in speech.parameters()) != 365719040
        or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in anchor.parameters())
    ):
        raise ValueError("Unexpected P65 speech or anchor weights")
    peak()
    return crosswave_stream.stream(anchor, speech, head)


@contextmanager
def listener():
    runtime()
    ref.protocol()
    with sdpa_kernel(SDPBackend.MATH):
        yield Reader(ref.ARM, build())


def prefetch(frozen, references):
    clips = {}
    for d, row in references.items():
        waves, hashes = ref.recordings(
            d, row["positions"], row["ticks"].tolist(), frozen["records"][d]["rows"]
        )
        if not np.array_equal(hashes, row["pcm_sha256"]):
            raise ValueError("Different PCM or position before timing")
        clips[d] = waves
    peak()
    return clips


@contextmanager
def attempt(path, stamp):
    path.mkdir(mode=0o700, exist_ok=False)
    write_once(path / "started.json", stamp)
    try:
        yield
    except BaseException as exc:
        write_once(path / "stopped.json", {
            "exception": type(exc).__name__,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "retained": sorted(p.name for p in path.glob("*.npz")),
        })
        raise


def recorded(path, domain, record, lengths, width, shape):
    rows = [
        ref.read(path / f"{domain}.{i:02}.npz", sha) for i, sha in enumerate(record["turns"])
    ]
    finals = trace.validate_turns(rows, lengths, width, shape)
    return rows, finals


def capture(cfg, hardware, frozen, references):
    path = ref.CAPTURE
    if path.exists() or ref.OUT.exists():
        raise ValueError("D44 timing already reserved or spent")
    clips = prefetch(frozen, references)
    before = time.perf_counter()
    model = build()
    stamp = {
        "export": pin(ref.EXPORT), "host": hardware, "setup_peak_rss_bytes": peak(),
        "build_s": time.perf_counter() - before, "setup_s": time.perf_counter() - CLOCK,
    }
    records = {}
    with attempt(path, stamp):
        start = time.perf_counter()
        cpu = time.process_time()
        session = model.session()
        for d in cfg["cohort"]["order"]:
            session.reset()
            turns = []
            for i, pcm in enumerate(clips[d]):
                row = trace.measure(session, pcm)
                turns.append(ref.save(path / f"{d}.{i:02}.npz", row))
                peak()
            records[d] = {"turns": turns}
        elapsed = time.perf_counter() - start
        cpu = time.process_time() - cpu
        stats = {"elapsed_s": elapsed, "cpu_s": cpu, "timed_peak_rss_bytes": peak()}
        write_once(path / "timed.json", {"turns": records, "cost": stats})
        del session
        before = time.perf_counter()
        for d in cfg["cohort"]["order"]:
            _, finals = recorded(
                path, d, records[d], cfg["cohort"]["ticks"][d], model.reader.width,
                model.wave.context.shape,
            )
            values = trace.audit(model, clips[d], finals, references[d])
            records[d]["audit"] = ref.save(path / f"{d}.batch.npz", values)
            peak()
        del model
        stats.update(batch_audit_s=time.perf_counter() - before, peak_rss_bytes=peak())
        if ref.provenance() != frozen["inputs"] or pin(ref.EXPORT) != stamp["export"]:
            raise ValueError("D44 source changed during capture")
        write_once(path / "complete.json", {"records": records, "cost": stats})
        result = replay(cfg, references)
        peak()
        write_once(ref.OUT, result)
    return result


def replay(cfg, references):
    path = ref.CAPTURE
    if (path / "stopped.json").exists():
        raise ValueError("Interrupted D44 timing is ineligible for replay")
    stamp, times, completed = (
        json.loads((path / f"{k}.json").read_bytes()) for k in ("started", "timed", "complete")
    )
    records, cost = completed["records"], completed["cost"]
    if (
        stamp["export"] != pin(ref.EXPORT)
        or stamp["host"]["cpu"] != "Apple M5" or stamp["host"]["threads"] != 1
        or list(records) != cfg["cohort"]["order"]
        or times["turns"] != {d: {"turns": row["turns"]} for d, row in records.items()}
        or times["cost"] != {k: cost[k] for k in ("elapsed_s", "cpu_s", "timed_peak_rss_bytes")}
        or not 0 < stamp["setup_peak_rss_bytes"] <= cost["timed_peak_rss_bytes"]
        <= cost["peak_rss_bytes"] <= MAX_RSS
        or not 0 < stamp["build_s"] <= stamp["setup_s"]
        or not all(np.isfinite(x) and x > 0 for x in (*cost.values(), stamp["setup_s"]))
    ):
        raise ValueError("Changed attempt, hardware, timing or memory evidence")
    groups = []
    summaries = {}
    active = 0
    limits = cfg["verification"]["limits"]
    for d, record in records.items():
        lengths = cfg["cohort"]["ticks"][d]
        width = references[d]["vectors"].shape[1]
        rows, _ = recorded(path, d, record, lengths, width, crosswave.Geometry())
        batch = ref.read(path / f"{d}.batch.npz", record["audit"])
        trace.validate_audit(batch, lengths, width)
        active += sum(int(t["timing_ns"].sum()) for t in rows)
        groups.append((references[d], rows, batch))
        summaries[d] = trace.summarize(groups[-1:], limits)
    summaries["all"] = trace.summarize(groups, limits)
    all_rows = summaries["all"]
    if (
        all_rows["turns"] != cfg["cohort"]["turns"]
        or all_rows["time"]["ticks"] != cfg["cohort"]["total_ticks"]
        or all_rows["native_prefix"]["comparisons"] != 3 * cfg["cohort"]["total_ticks"]
        or not 0 < active / 1e9 <= cost["elapsed_s"]
    ):
        raise ValueError("Invalid timing denominator or tick coverage")
    return {
        "inputs": stamp,
        "cost": cost | {"active_s": active / 1e9},
        "receipts": {k: digest(path / f"{k}.json") for k in ("started", "timed", "complete")},
        "arms": {ref.ARM: {"corpora": summaries, "records": records}},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("export", "verify-export", "capture", "verify"))
    stage = parser.parse_args().stage
    hardware = runtime()
    cfg = ref.protocol()
    if stage in ("export", "verify-export"):
        ref.export(cfg, stage == "verify-export")
        print(stage, digest(ref.EXPORT), peak(), flush=True)
        return
    frozen, references = ref.references(cfg)
    if stage == "capture":
        with sdpa_kernel(SDPBackend.MATH):
            result = capture(cfg, hardware, frozen, references)
    else:
        result = replay(cfg, references)
        if result != committed(ref.OUT):
            raise ValueError("Different restored scores, clocks or cache evidence")
    row = result["arms"][ref.ARM]["corpora"]["all"]
    print(stage, row["pass"], row["time"], row["score_max_error"], digest(ref.OUT), flush=True)


if __name__ == "__main__":
    main()

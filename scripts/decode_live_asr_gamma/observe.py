from __future__ import annotations

import os
import resource
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import decode_live_asr_metrics as metrics
import decode_live_asr_models as baseline
import decode_live_asr_panel as panel
import decode_live_asr_study as first
import numpy as np
from decode_word_note_align import match
from spoken_reasoning import sha, write_json

from . import design, diagnostics, hcrc, timing
from .pipeline import StreamingASR


def build(arm):
    if arm in design.CONTROLS:
        return baseline.recognizer(arm, {})
    if arm in design.CLOCKS:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    elif arm != "text_only":
        raise ValueError("Unknown streaming candidate")
    return StreamingASR.load(clock=arm in design.CLOCKS, native_times=arm == "gamma_native")


def samples(row, phase):
    if phase == design.EXTERNAL:
        audio = hcrc.pcm(row)
        data = audio.tobytes()
    else:
        data = panel.pcm(row)
        audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    if sha(data) != row["pcm"] or len(audio) != row["stop"] - row["start"]:
        raise ValueError("Changed waveform")
    return audio


def collect(phase, block, arm):
    started = int(os.environ[first.PREFIX + "ORIGIN"])
    model = build(arm)
    constructed = perf_counter_ns()
    raw = []
    paced = []
    try:
        silence = np.zeros(panel.SR, dtype=np.float32)
        if arm in design.CONTROLS:
            model.words(silence)
        else:
            timing.measure(model, silence)
        ready = perf_counter_ns()
        launch = {
            "launch_ms": (constructed - started) / 1e6,
            "warmup_ms": (ready - constructed) / 1e6,
            "ready_ms": (ready - started) / 1e6,
            "ready_cpu_ms": process_time_ns() / 1e6,
        }
        for row in design.block_rows(phase, block):
            pcm = samples(row, phase)
            real_time = phase != design.DEV and arm in design.CLOCKS
            result, elapsed, costs = timing.measure(model, pcm, paced=real_time)
            raw.append((row, result, elapsed, costs))
            if phase == design.DEV and arm in design.CLOCKS and row["kind"] != "brief" and len(paced) < 2:
                replay, actual, details = timing.measure(model, pcm, paced=True)
                paced.append(
                    {
                        "id": row["id"],
                        "ms": actual,
                        "costs": details,
                        "same_text": replay.speech.text == result.speech.text,
                        "same_output": replay == result,
                    }
                )
    finally:
        if hasattr(model, "close"):
            model.close()
    return raw, launch, paced


def diagnostics_for(phase, arm, row, result, elapsed, service):
    speech = result.speech
    n = row["stop"] - row["start"]
    if n - row["words"][-1][2] != panel.PAD:
        raise ValueError("Annotation offset changed")
    counts, edits = diagnostics.score(row, speech)
    payload = {
        "id": row["id"],
        "kind": row["kind"],
        "team": row["team"],
        "samples": n,
        "text_digest": panel.signature(speech.text),
        "output_digest": panel.signature([speech.text, speech.words]),
        "ms": elapsed,
        "costs": service,
        "status": result.status,
        "counts": counts,
        "edits": edits,
        "positions": diagnostics.reference_positions(row, speech),
    }
    if arm in design.CLOCKS:
        control = diagnostics.character_clock(speech.text, n / panel.SR)
        payload["character_both"] = metrics.score(row, control)["both"]
    if phase == design.EXTERNAL:
        ref = [metrics.tokens(w)[0] for w, _, _ in row["words"]]
        heard = metrics.tokens(speech.text)
        local = {i for i, t in enumerate(ref) if t in hcrc.LOCAL}
        hits = sum(i in local for i, j in match(ref, heard).pairs)
        payload["local"] = {
            "references": len(local),
            "matches": hits,
            "predictions": sum(t in hcrc.LOCAL for t in heard),
        }
    return payload


def worker(phase, block, arm):
    if os.environ.get(first.PREFIX + "PARENT") != str(os.getppid()) or os.getpgrp() != os.getpid():
        raise SystemExit("Expected a guarded worker")
    first.slot_end()
    if (
        os.getpriority(os.PRIO_PROCESS, 0) < first.LIMITS["nice"]
        or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or any(os.environ.get(key) != (None if arm == "default" else "1") for key in first.THREAD_LIMITS)
    ):
        raise SystemExit("Wrong CPU configuration")
    raw, launch, checks = collect(phase, block, arm)
    actual = hcrc.select()[0] if phase == design.EXTERNAL else panel.panel(phase)
    gold = {r["id"]: r for r in actual}
    rows = [
        diagnostics_for(phase, arm, gold[row["id"]], result, elapsed, costs)
        for row, result, elapsed, costs in raw
    ]
    report = {
        "warmup": launch,
        "rows": rows,
        "paced": checks,
        "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "process_cpu_ms": process_time_ns() / 1e6,
    }
    write_json(Path(os.environ[first.PREFIX + "RESULT"]), report)

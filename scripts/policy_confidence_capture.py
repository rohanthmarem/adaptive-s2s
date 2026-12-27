import argparse
import os
from pathlib import Path

from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_panel as panel


def disagreement(primary, batch):
    a, b = panel.tokens(primary), panel.tokens(batch)
    if not a or not b:
        return None
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y)))
        d = nxt
    return d[-1] / max(len(a), len(b))


def recognized(adapter, samples, chunk_size):
    turn = adapter.begin(0)
    try:
        for start in range(0, len(samples), chunk_size):
            if not turn.push(start, samples[start:start + chunk_size]):
                return "", turn.metrics()["status"]
        result = turn.stop(len(samples), samples)
        return result.text if result else "", turn.metrics()["status"]
    finally:
        turn.cancel()


def row(clip, text, batch, status):
    return {
        "key": clip["key"],
        "wav": clip["wav"],
        "status": "ok" if text.strip() else "asr_failure",
        "transcript": text.strip(),
        "disagreement": disagreement(text, batch),
        "batch_sha256": panel.digest(batch) if batch else None,
        "stream_status": status,
    }


def capture(clips):
    if (
        os.getenv("HF_HUB_OFFLINE") != "1"
        or os.getenv("TRANSFORMERS_OFFLINE") != "1"
        or os.getenv("OMP_NUM_THREADS") != "1"
    ):
        raise ValueError("Use single-thread offline ASR")

    import numpy as np
    import soundfile as sf
    import torch
    from faster_whisper.utils import _MODELS

    from adaptive_s2s.asr import cached_model_path
    from inkling_duplex.speech import (
        INPUT_RATE,
        VAD_FRAME,
        WhisperWordRecognizer,
        recognize_speech,
        to_rate,
    )
    from scripts import v6_live as live
    from scripts.v6_spoken_live import replay_args

    torch.set_num_threads(1)
    runtime = panel.read(panel.SOURCE / "protocol.json")["runtime"]
    asr = runtime["asr"]
    path = Path(cached_model_path(_MODELS["base.en"]))
    if path.name != asr["revision"]:
        raise ValueError("ASR revision changed")
    panel.checked(path / "model.bin", asr["model_sha256"])
    batch = WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    setup = live.streaming_options(replay_args(runtime, "gamma_text"))
    adapter = live.streaming_arguments(setup)["streaming_asr"]
    try:
        for clip in clips:
            source = panel.PCM / (clip["key"] + ".wav")
            panel.checked(source, clip["wav"])
            audio, rate = sf.read(source, dtype="float32")
            samples = to_rate(audio, rate, INPUT_RATE)
            if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
                raise ValueError("Invalid source PCM")
            try:
                text, status = recognized(adapter, samples, VAD_FRAME)
            except (ValueError, RuntimeError):
                text, status = "", "error"
            try:
                baseline = recognize_speech(
                    batch, samples, numeric_spacing=runtime["settings"]["asr_numeric_spacing"]
                ).text
            except (ValueError, RuntimeError):
                baseline = ""
            yield row(clip, text, baseline, status)
    finally:
        adapter.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--released", action="store_true", required=True)
    parser.parse_args()
    clips = panel.manifest()
    n = ledger.output("capture", capture(clips))
    records = ledger.read_rows("capture")
    ledger.validate_inputs(clips, records)
    print("clips", n, "recognized", sum(r["status"] == "ok" for r in records))

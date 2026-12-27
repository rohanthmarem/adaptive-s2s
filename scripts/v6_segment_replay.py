import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.delivery_model import SAMPLES
from adaptive_s2s.segmented_tone import SegmentedToneStream
from inkling_duplex.engine import Settings
from scripts.v6_cache import digest
from scripts.v6_context import waveform
from scripts.v6_token_replay import compare
from scripts.v6_vab import continuous_frames

ROOT = Path("out/encoder_v6")
AUDIO = ROOT / "ivie/audio/b-c2-f2_6.wav"
WORDS = ROOT / "note_demo/b-c2-f2_6_expanded_asr/words.json"


def recording():
    pcm = waveform(AUDIO)
    items = json.loads(WORDS.read_bytes())["words"]
    return pcm[: len(pcm) // SAMPLES * SAMPLES], [
        (w["text"], w["start"], w["end"]) for w in items
    ]


def timed(stream, audio):
    times = []
    for block in audio.reshape(-1, SAMPLES):
        start = perf_counter_ns()
        stream.push(block)
        times.append((perf_counter_ns() - start) / 1e6)
    return np.array(times)


def check(reference, candidate, words):
    for a, b in zip(reference.bridge_ticks(), candidate.bridge_ticks(), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)
    for a, b in zip(reference.voice_frames(), candidate.voice_frames(), strict=True):
        np.testing.assert_array_equal(a, b)
    rank = {"hesitation_logit": -0.5, "urgency_logit": 0.5}
    if (
        reference.ranking(rank) != candidate.ranking(rank)
        or reference.change_probability() != candidate.change_probability()
    ):
        raise ValueError("Dialogue evidence changed")
    before, after = reference.align(words), candidate.align(words)
    compare(after, before, "")
    if before != after:
        raise ValueError("Token packet changed")
    return {
        "ticks": reference.samples // SAMPLES,
        "words": len(after["words"]),
        "tokens": len(after["tokens"]),
        "word_assigned": sum(t["word_index"] is not None for t in after["tokens"]),
    }


def oracle(runtime, audio, stream):
    width = SegmentedToneStream.segment_ticks
    h = torch.from_numpy(continuous_frames(audio, width))[None]
    reset = torch.cat(
        [runtime.model.encode(block)[0] for block in h.split(4 * width, 1)], dim=1
    )
    errors = []
    cuts = sorted(
        {
            t
            for i in range(0, reset.size(1) + 1, width)
            for t in (i - 1, i, i + 1)
            if 0 < t <= reset.size(1)
        }
        | {reset.size(1)}
    )
    for t in cuts:
        direct = runtime.predict(reset[:, :t])["probs"]
        live = stream.predict(t)["probs"]
        errors.append(max(abs(v - live[k]) for k, v in direct.items()))
    if not max(errors) < 2e-5:
        raise ValueError("Stream diverged from independent reset reference")
    return {"prefixes": len(cuts), "max_posterior_error": max(errors)}


@torch.inference_mode()
def run(encoder):
    torch.set_num_threads(1)
    runtime = AffectRuntime.load(encoder)
    settings = Settings(affect_encoder=str(encoder), segmented_affect=True)
    audio, words = recording()
    width = SegmentedToneStream.segment_ticks
    if len(audio) <= width * SAMPLES or not runtime.units:
        raise ValueError("Requires packaged token encoder and long audio")
    timed(settings.affect_stream(runtime), audio[: (width + 6) * SAMPLES])
    timing = {"standard": [], "segmented": []}
    report = {}
    for first in [True, False]:
        arms = {
            "standard": runtime.stream(),
            "segmented": settings.affect_stream(runtime),
        }
        for k in list(arms) if first else reversed(arms):
            timing[k].append(timed(arms[k], audio))
        checked = check(arms["standard"], arms["segmented"], words)
        if first:
            report.update(checked)
            report.update(oracle(runtime, audio, arms["segmented"]))
            full, seg = (s.predict(checked["ticks"])["probs"] for s in arms.values())
            report["largest_change"] = max(abs(full[k] - seg[k]) for k in full)
        elif checked != {k: report[k] for k in checked}:
            raise ValueError("Unstable packet")

    def stats(times):
        return dict(
            zip(
                ["p50", "p95", "p99"],
                np.percentile(times, [50, 95, 99]).tolist(),
                strict=True,
            )
        )

    report.update(
        weights=digest(encoder / "ticks.onnx"),
        readout=digest(encoder / "readout.pt"),
        audio=digest(AUDIO),
        asr=digest(WORDS),
        repeats=2,
        segment_ticks=width,
        first_change_ms=(width + 1) * 80,
        push_ms={
            arm: {
                "early": stats(np.array(times)[:, :width]),
                "late": stats(np.array(times)[:, width:]),
            }
            for arm, times in timing.items()
        },
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    summary = run(args.encoder)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["push_ms"], summary["max_posterior_error"], summary["largest_change"])

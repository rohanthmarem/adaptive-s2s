from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum

from .common import require, sha
from .riff import parse_bounds


MAX_AUDIO_BYTES = 64 * 1024**2
HEADER_BYTES = 44
RATES = (24000, 44100, 48000, 96000, 192000)


def wav_info(data):
    require(type(data) is bytes and HEADER_BYTES < len(data) <= MAX_AUDIO_BYTES, "audio_size")
    require(data[12:20] == b"fmt \x10\x00\x00\x00" and data[36:40] == b"data", "noncanonical_header")
    layout = parse_bounds(memoryview(data))
    tag, channels, rate, bits, stride = layout["format"]
    require((tag, channels, bits, stride) == (1, 1, 16, 2) and rate in RATES and layout["format_valid"],
            "unexpected_pcm")
    require(layout["header_bytes"] == HEADER_BYTES and layout["physical_minus_data"] == 0
            and layout["physical_body"] % stride == 0, "truncated_pcm")
    short = layout["physical_minus_riff"]
    require(short in (0, 4) and layout["physical_body"] >= short, "unsupported_riff_size")
    return {"sha256": sha(data), "pcm_sha256": sha(memoryview(data)[HEADER_BYTES:]),
            "rate": rate, "frames": layout["physical_body"] // stride, "riff_short_bytes": short}


def inventory(records):
    clips = [clip for row in records.values() for clip in row["audio"]]
    unique, rates = {}, defaultdict(Counter)
    for clip in clips:
        require(unique.setdefault(clip["sha256"], clip) == clip, "inconsistent_waveform")
        rate = rates[str(clip["rate"])]
        rate["clips"] += 1
        rate["frames"] += clip["frames"]
        rate["riff_short"] += int(clip["riff_short_bytes"] == 4)

    def duration(items):
        return round(fsum(x["frames"] / x["rate"] for x in items) * 1000)

    return {
        "turns": len(clips),
        "unique": len(unique),
        "duration_ms": duration(clips),
        "unique_duration_ms": duration(unique.values()),
        "frames": sum(item["frames"] for item in clips),
        "rates": {key: dict(counts) for key, counts in rates.items()},
    }


def resample16(data, clip):
    import numpy as np
    import soxr

    require(wav_info(data) == clip, "changed_wav")
    pcm = np.frombuffer(data, dtype="<i2", offset=HEADER_BYTES)
    require(len(pcm) == clip["frames"], "incomplete_waveform")
    samples = pcm.astype(np.float32)
    samples *= np.float32(1 / 32768)
    rate = clip["rate"]
    output = soxr.resample(samples, rate, 16000, quality="HQ")
    require(output.ndim == 1 and output.dtype == np.float32 and len(output) > 0
            and abs(len(output) * rate - len(samples) * 16000) <= rate
            and bool(np.isfinite(output).all()), "invalid_resampling")
    return output

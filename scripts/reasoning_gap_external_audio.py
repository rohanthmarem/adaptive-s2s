import numpy as np
from reasoning_gap_data import require
from reasoning_gap_external_data import CONTROL

RATE = 16000
PACKET = 512
TICK = 1280
POST = CONTROL["postroll_ms"] * RATE // 1000
KERNEL = np.sinc((np.arange(61) - 30) / 3) * np.hamming(61)
KERNEL = (2 * KERNEL / KERNEL.sum()).astype(np.float32)


def causal_16k(signal):
    up = np.zeros(2 * len(signal), np.float32)
    up[::2] = signal
    n = len(up) // 3
    return np.convolve(up, KERNEL, mode="full")[: 3 * n : 3].copy()


def waveform(clip, postroll=POST):
    payload = clip.audio()
    if len(payload) == clip.samples * 4:
        signal = np.frombuffer(payload, dtype="<f4")
    else:
        require(len(payload) == clip.samples * 2, "Invalid sample width")
        signal = np.frombuffer(payload, dtype="<i2").astype(np.float32) / np.float32(
            32768
        )
    if clip.rate == RATE:
        result = np.pad(signal, (0, postroll))
    else:
        require(clip.rate == 24000 and postroll % 2 == 0, "Unexpected source clock")
        result = causal_16k(np.pad(signal, (0, 3 * postroll // 2)))
    require(
        result.shape == (clip.samples * RATE // clip.rate + postroll,)
        and result.dtype == np.float32
        and np.all(np.isfinite(result)),
        "Bad waveform or sample count",
    )
    return result[: len(result) // PACKET * PACKET]

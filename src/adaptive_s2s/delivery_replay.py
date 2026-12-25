from functools import cache
from hashlib import file_digest

import numpy as np

from .audio import resample

CODEC = "kyutai/mimi-09b782f0-8x2048"
SAMPLE_RATE = 24000
FRAME = 1920
BATCH = 32
BOOKS = 8
WEIGHTS_SHA256 = "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50"


@cache
def _weights() -> str:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "kyutai/moshiko-pytorch-bf16",
        "tokenizer-e351c8d8-checkpoint125.safetensors",
        revision="2bfc9ae6e89079a5cc7ed2a68436010d91a3d289",
    )
    with open(path, "rb") as f:
        if file_digest(f, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Mimi weights failed SHA-256 verification")
    return path


def _codec(frames: int):
    try:
        import rustymimi
    except ImportError as exc:
        raise RuntimeError("Audio replay requires rustymimi==0.4.1") from exc
    return rustymimi.Tokenizer(_weights(), num_codebooks=BOOKS, max_seq_len=2 * frames)


def encode_replay(audio16k: np.ndarray) -> dict:
    audio = np.asarray(audio16k, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Replay needs nonempty finite mono audio")
    audio = resample(audio, 16000, SAMPLE_RATE)
    samples = len(audio)
    padded = np.pad(audio, (0, -samples % FRAME))
    codec = _codec(len(padded) // FRAME)
    frames = []
    for start in range(0, len(padded), BATCH * FRAME):
        codes = codec.encode_step(padded[None, None, start : start + BATCH * FRAME])
        frames.extend(codes[0].T.tolist())
    return {"codec": CODEC, "samples_24k": samples, "frames": frames}


def decode_replay(packet: dict) -> np.ndarray:
    if not isinstance(packet, dict) or packet.get("codec") != CODEC:
        raise ValueError("Unsupported replay codec")
    samples = packet.get("samples_24k")
    frames = packet.get("frames")
    if type(samples) is not int or samples <= 0 or not isinstance(frames, list):
        raise ValueError("Invalid replay length or frames")
    if len(frames) != (samples + FRAME - 1) // FRAME:
        raise ValueError("Replay frames do not match the declared duration")
    for frame in frames:
        if not isinstance(frame, list) or len(frame) != BOOKS:
            raise ValueError("Expected eight Mimi codes per frame")
        if any(type(code) is not int or not 0 <= code < 2048 for code in frame):
            raise ValueError("Invalid Mimi code")
    codec = _codec(len(frames))
    output = np.empty(samples, np.float32)
    for start in range(0, len(frames), BATCH):
        codes = np.array(frames[start : start + BATCH], dtype=np.uint32)
        pcm = codec.decode_step(np.ascontiguousarray(codes.T[None]))[0, 0]
        target = output[start * FRAME : (start + BATCH) * FRAME]
        target[:] = pcm[: len(target)]
    return output

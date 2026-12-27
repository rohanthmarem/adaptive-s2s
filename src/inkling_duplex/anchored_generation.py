from dataclasses import dataclass
from math import log
from time import perf_counter

from .apple_generation import greedy_ids


@dataclass(frozen=True)
class AnchoredReply:
    tokens: list[int]
    changed_from_text: int
    changed_from_audio: int
    first: float
    elapsed: float


def choose(xp, text, audio, weight, floor):
    if (
        not 0 <= weight <= 1
        or not 0 < floor <= 1
        or text.shape != audio.shape
        or text.ndim != 2
        or text.shape[0] != 1
        or not text.shape[1]
    ):
        raise ValueError(
            "Expected two finite vocabulary rows, a blend in [0,1] and a positive relative floor"
        )
    x = text.astype(xp.float32)
    y = audio.astype(xp.float32)
    valid = xp.all(xp.isfinite(x)) & xp.all(xp.isfinite(y))
    lexical = x - xp.max(x, axis=-1, keepdims=True)
    acoustic = y - xp.max(y, axis=-1, keepdims=True)
    pooled = (1 - weight) * lexical + weight * acoustic
    supported = xp.where(lexical >= log(floor), pooled, -float("inf"))
    return xp.argmax(supported, axis=-1), xp.argmax(x, axis=-1), xp.argmax(y, axis=-1), valid


def generate(
    decoder,
    text_prompt,
    audio_prompt,
    features,
    pad,
    stops,
    limit,
    *,
    weight=0.5,
    floor=0.1,
    xp=None,
):
    if features.get("bridge") is None or features.get("slots") is None:
        raise ValueError("A trained audio bridge and slots are required")
    if xp is None:
        import mlx.core as xp

    start = perf_counter()
    prefixes = (decoder.prefix(text_prompt, pad), decoder.prefix(audio_prompt, pad, **features))
    text_cache = decoder.text.make_cache()
    audio_cache = decoder.text.make_cache()
    if text_cache is audio_cache:
        raise RuntimeError("Each generation branch requires a fresh cache")
    setup = perf_counter() - start
    from_text = from_audio = 0

    def step(last):
        nonlocal from_text, from_audio
        if last is None:
            (t, t_embed), (a, a_embed) = prefixes
        else:
            t = a = xp.array([[last]], dtype=xp.int32)
            t_embed = a_embed = None
        x = decoder.advance(t, text_cache, t_embed)
        y = decoder.advance(a, audio_cache, a_embed)
        token, lexical, acoustic, valid = choose(xp, x, y, weight, floor)
        if hasattr(xp, "eval"):
            xp.eval(token, lexical, acoustic, valid)
        if not valid.item():
            raise FloatingPointError("Non-finite conditional generation scores")
        selected = int(token.item())
        from_text += int(selected != lexical.item())
        from_audio += int(selected != acoustic.item())
        return selected

    output, first, elapsed = greedy_ids(step, stops, limit)
    return AnchoredReply(output, from_text, from_audio, first + setup, elapsed + setup)

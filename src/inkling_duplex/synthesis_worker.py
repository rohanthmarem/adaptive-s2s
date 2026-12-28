from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from threading import get_native_id
from time import perf_counter_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .speech import KokoroOnnxVoice


@dataclass(frozen=True, slots=True)
class WarmedSynthesis:
    pool: ThreadPoolExecutor
    thread_id: int
    warm_ms: float


@contextmanager
def warmed_synthesis(voice: KokoroOnnxVoice) -> Iterator[WarmedSynthesis]:
    if voice._ready:
        raise ValueError("Pass a fresh voice before its first warmup")

    def warm():
        started = perf_counter_ns()
        voice.warm()
        if not voice._ready:
            raise RuntimeError("Kokoro warmup did not produce audio")
        return get_native_id(), (perf_counter_ns() - started) / 1e6

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-tts")
    try:
        thread_id, elapsed = pool.submit(warm).result()
        yield WarmedSynthesis(pool, thread_id, elapsed)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

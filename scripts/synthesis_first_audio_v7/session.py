from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from threading import get_native_id
from time import perf_counter_ns

from inkling_duplex.synthesis_worker import warmed_synthesis


@dataclass(frozen=True, slots=True)
class Preparation:
    pool: ThreadPoolExecutor
    warm_thread: int
    started_thread: int | None
    warm_ms: float


@contextmanager
def prepare(voice, arm):
    if arm == "W":
        with warmed_synthesis(voice) as worker:
            yield Preparation(worker.pool, worker.thread_id, worker.thread_id, worker.warm_ms)
        return
    if arm not in ("L", "P") or voice._ready:
        raise ValueError("Expected a registered main-thread control and a fresh voice")
    began = perf_counter_ns()
    voice.warm()
    warm_ms = (perf_counter_ns() - began) / 1e6
    if not voice._ready:
        raise RuntimeError("Kokoro warmup did not produce audio")
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-tts") as pool:
        started_thread = pool.submit(get_native_id).result() if arm == "P" else None
        yield Preparation(pool, get_native_id(), started_thread, warm_ms)

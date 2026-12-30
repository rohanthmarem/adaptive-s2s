from __future__ import annotations

import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from time import perf_counter_ns, thread_time_ns

from scripts.reasoning_audio_repair.common import pin, require


CAPACITY = 4
SIZES = (1280,) * 62 + (320,)
STAGES = ("load", "begin", "finish", "close")


class Lane:
    def __init__(self, arm, load, expected_pcm, trace, *, now=perf_counter_ns, cpu=thread_time_ns):
        require(arm in ("serial", "worker"), "lane_arm")
        self.log = trace["lane"] = {"arm": arm, "calls": [], "stages": {}, "peak_reserved": 0}
        self.now, self.cpu = now, cpu
        self._front = get_ident()
        self._owner = None
        self._engine = self._turn = None
        self._expected = expected_pcm
        self._digest = hashlib.sha256()
        self._handled = 0
        self._pending = deque()
        self._stop = Event()
        self._state = "loading"
        self._pool = ThreadPoolExecutor(1, "d48-asr") if arm == "worker" else None
        try:
            self._stage("load", self._load, load)
            self._state = "ready"
        except BaseException:
            self.close()
            raise

    def _load(self, load):
        self._engine = load()

    def _call(self, record, fn, *args):
        ident = get_ident()
        if self._owner is None:
            self._owner = ident
            self.log["separate_thread"] = ident != self._front
        require(self._owner == ident and (ident != self._front) == (self._pool is not None), "asr_owner")
        start, cpu = self.now(), self.cpu()
        try:
            return fn(*args)
        except BaseException as exc:
            self.log.setdefault("failure", type(exc).__name__)
            self._stop.set()
            raise
        finally:
            record.extend((start, self.now(), self.cpu() - cpu))

    def _stage(self, name, fn, *args):
        require(name not in self.log["stages"], "duplicate_stage")
        record = self.log["stages"][name] = []
        if self._pool is None:
            return self._call(record, fn, *args)
        return self._pool.submit(self._call, record, fn, *args).result()

    def _check(self, state):
        require(get_ident() == self._front and self._state == state and not self._stop.is_set(), "inactive_lane")

    def _begin(self):
        self._turn = self._engine.begin()

    def begin(self):
        self._check("ready")
        self._stage("begin", self._begin)
        self._state = "open"
        return self

    def _deliver(self, index, block, record):
        if self._stop.is_set():
            return
        try:
            require(self._handled == index, "out_of_order_asr")
            self._digest.update(block)
            self._call(record, self._turn.push, block)
            self._handled += 1
        except BaseException:
            self._stop.set()
            raise

    def _collect(self, *, drain=False):
        while self._pending and (drain or self._pending[0].done()):
            self._pending.popleft().result()

    def _revoke(self):
        self._stop.set()
        for future in self._pending:
            future.cancel()

    def push(self, block):
        require(get_ident() == self._front, "foreign_owner")
        try:
            self._collect()
            self._check("open")
            require(len(self._pending) < CAPACITY, "asr_queue_full")
            calls = self.log["calls"]
            index = len(calls)
            require(index < len(SIZES) and block.shape == (SIZES[index],) and block.dtype.str == "<f4"
                    and block.flags.c_contiguous and not block.flags.writeable
                    and type(block.base) is bytes and len(block.base) == block.nbytes, "asr_packet")
            self.log["peak_reserved"] = max(self.log["peak_reserved"], len(self._pending) + 1)
            record = [self.now()]
            calls.append(record)
            if self._pool is None:
                self._deliver(index, block, record)
            else:
                self._pending.append(self._pool.submit(self._deliver, index, block, record))
        except BaseException:
            self._revoke()
            raise

    def _finish(self):
        require(self._handled == len(SIZES) and self._digest.hexdigest() == self._expected, "asr_pcm_changed")
        self.log.update(completed=self._handled, pcm_sha256=self._digest.hexdigest())
        result = self._turn.finish()
        self._turn = None
        return result

    def finish(self):
        require(get_ident() == self._front, "foreign_owner")
        try:
            self._check("open")
            require(len(self.log["calls"]) == len(SIZES), "incomplete_asr")
            self._state = "draining"
            self.log["drain_begin_ns"] = self.now()
            self._collect(drain=True)
            self.log["drained_ns"] = self.now()
            self._check("draining")
            result = self._stage("finish", self._finish)
            require(result.status == "ok" and result.speech.words, "unusable_alignment")
            words = result.speech.words
            require(" ".join(w[0] for w in words) == result.speech.text, "alignment_text")
            previous = 0
            for _, start, end in words:
                require(previous <= start < end <= sum(SIZES) / 16000, "alignment_extent")
                previous = end
            self.log["words_sha256"] = pin(words)
            self._state = "finished"
            return result
        except BaseException:
            self._revoke()
            raise

    def cancel(self):
        require(get_ident() == self._front, "foreign_owner")
        if self._state not in ("closed", "finished"):
            self._revoke()
            self._state = "cancelled"

    def _release(self):
        if self._engine is None:
            return
        engine = self._engine
        try:
            if self._turn is not None:
                self._turn.cancel()
        finally:
            self._turn = None
            engine.close()
            self._engine = None
        fields = (engine.active, engine.decoder, engine.runtime, engine.head)
        require(all(field is None for field in fields), "asr_retained")
        self.active, self.decoder, self.runtime, self.head = fields
        self.log["released"] = True

    def close(self):
        require(get_ident() == self._front, "foreign_owner")
        if self._state == "closed":
            return
        self._revoke()
        self._state = "closed"
        try:
            self._stage("close", self._release)
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
            self.log["joined"] = self._pool is not None
            self._pending.clear()

    def relative(self, origin):
        require(self._state == "closed" and self.log.get("released") and "origin" not in self.log, "lane_clock")
        for record in self.log["calls"]:
            require(len(record) == 4, "missing_asr_call")
            record[:3] = [value - origin for value in record[:3]]
        for name in STAGES:
            record = self.log["stages"][name]
            record[:2] = [value - origin for value in record[:2]]
        for name in ("drain_begin_ns", "drained_ns"):
            self.log[name] -= origin
        self.log["origin"] = "capture"

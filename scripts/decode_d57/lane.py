from __future__ import annotations

from threading import Lock, get_ident
from time import perf_counter_ns, thread_time_ns

import numpy as np

from scripts.decode_d51.observe import owner
from scripts.decode_d55.capture import Declined

from . import ARMS, CAPACITIES, NS, PERIOD, RATE, TICK, require, sha


class Refused(Exception):
    pass


class Ring:
    def __init__(self, cap):
        require(type(cap) is int and cap in CAPACITIES.values(), "permits")
        self._storage = [bytearray(4 * TICK) for _ in range(cap + 1)]
        self._views = [np.frombuffer(memoryview(b).toreadonly(), "<f4") for b in self._storage]
        self._active = {}
        self.nbytes = sum(map(len, self._storage))

    def acquire(self, seq, raw):
        slot = seq % len(self._storage)
        require(slot not in self._active and 0 < len(raw) <= TICK * 4 and len(raw) % 4 == 0, "slot or size")
        memoryview(self._storage[slot])[:len(raw)] = raw
        block = self._views[slot][:len(raw) // 4]
        require(not block.flags.writeable and np.isfinite(block).all(), "finite readonly PCM")
        self._active[slot] = (seq, block)
        return block

    def get(self, seq):
        tag, data = self._active.get(seq % len(self._storage), (None, None))
        require(tag == seq, "stale ticket")
        return data

    def release(self, seq):
        self.get(seq)
        del self._active[seq % len(self._storage)]

    def tickets(self):
        return sorted(ticket for ticket, _ in self._active.values())


def bounded(samples):
    class Bounded(owner(samples)):
        def __init__(self, load, row, cap, *, now=perf_counter_ns):
            require(row["arm"] in ARMS and row["samples"] == samples, "assignment")
            self.row = row
            self.cap, self.ring = cap, Ring(cap)
            self.packets = row["packets"] = []
            self.events = row["updates"] = []
            self._lock = Lock()
            self._tap = self._native = self._current = None
            self._finishing = False
            self._staged = []
            self._watermark = 0
            super().__init__("worker", load, row["identity"]["input"], row, now=now)
            self.log.update(buffers=cap + 1, bytes=self.ring.nbytes, suppressed=0)

        def _begin(self):
            super()._begin()
            stream = self._turn.decoder._stream
            require(stream._update_interval == 1.0 and "update_transcription" not in vars(stream), "callback")
            self._tap, self._native = stream, stream.update_transcription
            stream.update_transcription = self._observe

        def _observe(self, flags=0):
            start, cpu = self.now(), thread_time_ns()
            result = self._native(flags)
            end, cost = self.now(), thread_time_ns() - cpu
            lines = [[sha(line.text.encode()), line.is_complete] for line in result.lines]
            self._staged.append(dict(samples=self._watermark, stop=self._finishing, start=start, end=end,
                                     lines=lines, cpu=cost))
            return result

        def _publish(self):
            for event in self._staged:
                event.update(sequence=len(self.events) + 1, published=self.now())
                self.events.append(event)
            self._staged.clear()

        def _consume(self, seq):
            packet = self.packets[seq]
            with self._lock:
                if self._stop.is_set():
                    return
                packet["entered"] = self.now()
            block = self.ring.get(seq)
            self._watermark = packet["samples"]
            record = self.log["calls"][seq]
            super()._deliver(seq, block, record)
            with self._lock:
                if self._stop.is_set():
                    self.log["suppressed"] += len(self._staged)
                    self._staged.clear()
                else:
                    self._publish()
                    packet["ready"] = self.now()

        def _retire(self, seq):
            packet = self.packets[seq]
            require(sha(self.ring.get(seq)) == packet["pcm"], "changed slot")
            self.ring.release(seq)
            packet["retired"] = self.now()

        def _collect(self, *, drain=False):
            while self._pending and (drain or self._pending[0].done()):
                seq = len(self.log["calls"]) - len(self._pending)
                self._pending[0].result()
                self._pending.popleft()
                self._retire(seq)

        def receive(self, payload, started):
            self._check("open")
            seq = len(self.packets)
            offset = seq * TICK
            n = min(offset + TICK, samples)
            due = self.row["origin"] + n * NS // RATE
            require(self._current is None and offset < samples and len(payload) == samples * 4
                    and started >= due, "arrival")
            raw = memoryview(payload)[4 * offset:4 * n]
            block = self.ring.acquire(seq, raw)
            self._current = dict(seq=seq, slot=seq % (self.cap + 1), samples=n, due=due, start=started, pcm=sha(raw))
            self.packets.append(self._current)
            return block

        def wait_head(self, future, until):
            remaining = until - self.now()
            if remaining <= 0:
                return False
            try:
                future.result(timeout=remaining / NS)
            except TimeoutError:
                if not future.done():
                    return False
                future.result()
            return True

        def _admit(self, packet):
            cutoff = packet["due"] + PERIOD
            if packet["depth"] == self.cap:
                start, cpu = self.now(), thread_time_ns()
                done = self.wait_head(self._pending[0], cutoff)
                packet.update(wait=[start, self.now()], wait_cpu=thread_time_ns() - cpu)
                if done:
                    self._collect()
                if not done or self.now() > cutoff:
                    self._refuse()
            self._check("open")
            seq = packet["seq"]
            require(seq == len(self.log["calls"]) and len(self._pending) < self.cap, "reservation")
            posted = self.now()
            if packet["depth"] == self.cap and posted > cutoff:
                self._refuse()
            packet["submit"] = posted
            self.log["calls"].append([posted])
            self._pending.append(self._pool.submit(self._consume, seq))
            self.log["peak_reserved"] = max(self.log["peak_reserved"], len(self._pending))

        def _refuse(self):
            with self._lock:
                self._stop.set()
                self.log.update(refused_ns=self.now(), unretired_at_cancel=len(self._pending),
                                unfinished_at_cancel=sum(not f.done() for f in self._pending))
            self._revoke()
            raise Refused

        def push(self, block):
            require(get_ident() == self._front and self._current is not None, "ingress")
            self._collect()
            self._check("open")
            packet = self._current
            seq = packet["seq"]
            require(block is self.ring.get(seq) and "check" not in packet, "ticket")
            depth = len(self._pending)
            packet.update(check=self.now(), depth=depth, oldest=seq - depth if depth else None)
            if depth < self.cap or self.row["arm"] == "wait":
                self._admit(packet)
            packet["listener_begin"] = self.now()

        def scored(self, scores):
            self._check("open")
            packet = self._current
            require(packet is not None and "listener_begin" in packet, "listener")
            if scores is not None:
                require(scores.shape == (1, 8) and scores.dtype.str == "<f4" and np.isfinite(scores).all(),
                        "listener scores")
            packet.update(score=sha(scores) if scores is not None else None, listener=self.now())
            if "submit" not in packet:
                self._admit(packet)
            packet["front"] = self.now()
            self._current = None

        def _finish(self):
            self._finishing = True
            result = super()._finish()
            with self._lock:
                self._publish()
            if result.status != "ok":
                require(result.status in {"empty", "over_window", "no_ticks", "unsupported", "no_path", "invalid"}
                        and not result.speech.words, "unknown decline")
                raise Declined(result)
            return result

        def _release(self):
            if self._tap is not None:
                del self._tap.update_transcription
                self._tap = self._native = None
            super()._release()

        def close(self):
            if self._state == "closed":
                return
            self.log["closing"] = self.now()
            try:
                super().close()
            finally:
                for seq in self.ring.tickets():
                    self._retire(seq)
                self._current = None
                self.log.update(occupied_after_close=len(self.ring.tickets()), closed=self.now())

    return Bounded

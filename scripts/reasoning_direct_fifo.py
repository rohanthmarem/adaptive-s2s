from __future__ import annotations

import os
import select
import time

from reasoning_direct_native import Expired, Link, packet, timer
from reasoning_direct_records import LIMIT_S
from reasoning_direct_store import parse, require

FIRST_FILL = 4096
REFILL = FIRST_FILL - 4


def frame(message: bytes, sent: int) -> bytes:
    require(type(sent) is int and sent >= 1, "Missing FIFO readiness byte")
    require(message.endswith(b"\n") and message.count(b"\n") == 1 and message.strip(), "Expected one request")
    end = sent + len(message)
    boundary = FIRST_FILL + max(0, (end - FIRST_FILL + REFILL - 1) // REFILL) * REFILL
    return message + b" " * (boundary - end)


class FramedLink(Link):
    def __init__(self, stack, directory):
        super().__init__(stack, directory)
        self.sent_bytes = 1

    def exchange(self, row, check):
        message = frame(packet(row), self.sent_bytes)
        self.sent_bytes += len(message)
        require(self.ready() and not select.select([self.receive], [], [], 0)[0], "Stale decoder data")
        data = bytearray()
        start = time.monotonic()
        with timer(LIMIT_S, self.stop):
            require(os.write(self.send, message) == len(message), "Partial request")
            while not data.endswith(b"\n"):
                if select.select([self.receive], [], [], 0.08)[0]:
                    block = os.read(self.receive, 65536)
                    require(block and len(data) + len(block) <= 65536, "Invalid response framing")
                    data.extend(block)
                if not data.endswith(b"\n"):
                    check()
            elapsed = time.monotonic() - start
        if elapsed > LIMIT_S:
            raise Expired()
        require(data.count(b"\n") == 1 and self.ready(), "Multiple or incomplete responses")
        return parse(bytes(data)), elapsed

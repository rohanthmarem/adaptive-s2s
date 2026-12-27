from __future__ import annotations

import ctypes
import struct
import threading
from collections import Counter

from reasoning_branch import Branch, Cursor, Receipt, Request
from reasoning_branch_state import LlamaSlot


class TokenTape:
    def __init__(self, request: Request):
        self.owner = request.owner
        self.tokens = self.ledger = request.base
        self.work = []
        self.slot = LlamaSlot(
            self,
            1,
            lock=threading.Lock(),
            cursor=lambda: Cursor(self.owner, self.ledger),
            record=self.record,
            prefill=self.prefill,
        )

    def record(self, tokens):
        self.ledger = tokens

    def prefill(self, suffix):
        self.tokens += suffix
        self.work.append(len(suffix))

    def llama_n_seq_max(self, context):
        return 1

    def llama_n_ctx_seq(self, context):
        return self.owner.context

    def llama_get_memory(self, context):
        return context

    def llama_synchronize(self, context):
        return None

    def llama_memory_seq_pos_max(self, memory, sequence):
        return len(self.tokens) - 1

    def llama_memory_seq_rm(self, memory, sequence, start, stop):
        if (memory, sequence, start, stop) != (1, 0, -1, -1):
            raise ValueError("Expected a whole slot clear")
        self.tokens = ()
        return True

    def llama_state_seq_get_size(self, context, sequence):
        return len(self.tokens) * 4

    def llama_state_seq_get_data(self, context, view, count, sequence):
        data = struct.pack(f"<{len(self.tokens)}I", *self.tokens)
        if count != len(view) or count != len(data):
            raise ValueError("Unexpected state size")
        ctypes.memmove(view, data, count)
        return count

    def llama_state_seq_set_data(self, context, view, count, sequence):
        if self.tokens or len(view) != count:
            raise ValueError("The sequence is not empty or the snapshot is truncated")
        self.tokens = struct.unpack(f"<{count // 4}I", view)
        return count


def replay(request, encode, spoken, *, eligible=True):
    tape = TokenTape(request)
    cache = Branch(tape.slot, encode)
    if not eligible:
        return "budget_skip"
    ticket = cache.before_reply(request)
    if ticket.status != "captured":
        return ticket.status
    spoken_ids = tuple(encode(spoken))
    tape.tokens = tape.ledger = request.tokens + spoken_ids
    receipt = Receipt(request, spoken, request.next_primer(spoken), True, True)
    outcome = cache.after_release(ticket, lambda: receipt)
    expected = tuple(encode(receipt.next_primer))
    if (
        outcome != "primed"
        or tape.tokens != expected
        or tape.ledger != expected
        or tape.work != [len(expected) - len(request.base)]
    ):
        raise ValueError("Next primer differs from a fresh, full rendering")
    return outcome


def isolation(request, encode, spoken):
    from dataclasses import replace

    statuses = Counter()
    owner = request.owner
    bad = [
        replace(owner, **{field: getattr(owner, field) + "!"})
        for field in ("session", "instance", "weights", "adapters", "tokenizer", "execution", "generation")
    ]
    bad.extend(replace(owner, **{field: getattr(owner, field) + 1}) for field in ("turn", "revision"))
    original = Receipt(request, spoken, request.next_primer(spoken), True, True)
    for key in (*range(len(bad)), "cue", "asr", "history", "stale", "partial", "cancel", "speech"):
        tape = TokenTape(request)
        cache = Branch(tape.slot, encode)
        ticket = cache.before_reply(request)
        if ticket.status != "captured":
            raise ValueError("Isolation control must start with a captured state")
        start = tape.tokens = tape.ledger = request.tokens + tuple(encode(spoken))
        receipt = original
        if isinstance(key, int):
            tape.owner = bad[key]
        elif key in ("asr", "cue"):
            field = "transcript" if key == "asr" else "cue"
            receipt = replace(original, request=replace(request, **{field: getattr(request, field) + "!"}))
        elif key == "history":
            receipt = replace(original, next_primer=original.next_primer[1:])
        elif key == "stale":
            receipt = replace(original, endpoint_released=False)
        elif key == "partial":
            receipt = replace(original, reply_complete=False)
        elif key == "cancel":
            cache.cancel(ticket)
        elif key == "speech":
            receipt = replace(original, spoken=spoken + "!")
        result = cache.after_release(ticket, lambda value=receipt: value)
        if result == "primed" or tape.work or tape.tokens != start or tape.ledger != start:
            raise ValueError("Invalidated transaction touched a live sequence")
        if cache.after_release(ticket, lambda: original) != "inactive":
            raise ValueError("Replayed a consumed transaction")
        statuses[result] += 1
    return statuses

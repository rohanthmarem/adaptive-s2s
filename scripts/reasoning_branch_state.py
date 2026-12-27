from __future__ import annotations

import ctypes as ct
from collections.abc import Callable
from contextlib import AbstractContextManager

from reasoning_branch import Cursor, Tokens


def bind(library):
    pointer = ct.c_void_p
    index = ct.c_int32
    count = ct.c_size_t
    data = ct.POINTER(ct.c_uint8)
    signatures = {
        "llama_n_seq_max": (ct.c_uint32, pointer),
        "llama_n_ctx_seq": (ct.c_uint32, pointer),
        "llama_get_memory": (pointer, pointer),
        "llama_synchronize": (None, pointer),
        "llama_memory_seq_pos_max": (index, pointer, index),
        "llama_memory_seq_rm": (ct.c_bool, pointer, index, index, index),
        "llama_state_seq_get_size": (count, pointer, index),
        "llama_state_seq_get_data": (count, pointer, data, count, index),
        "llama_state_seq_set_data": (count, pointer, data, count, index),
    }
    for name, (result, *args) in signatures.items():
        function = getattr(library, name)
        function.restype = result
        function.argtypes = args
    return library


class LlamaSlot:
    def __init__(
        self,
        api,
        context,
        *,
        lock: AbstractContextManager,
        cursor: Callable[[], Cursor],
        record: Callable[[Tokens], None],
        prefill: Callable[[Tokens], None],
    ):
        if not context or api.llama_n_seq_max(context) != 1:
            raise ValueError("Expected an exclusive b13718 decoder context")
        self.api = api
        self.context = context
        self.memory = api.llama_get_memory(context)
        if not self.memory:
            raise ValueError("No sequence memory")
        self.lock = lock
        self._read = cursor
        self._record = record
        self._prefill = prefill

    def _length(self):
        return self.api.llama_memory_seq_pos_max(self.memory, 0) + 1

    def cursor(self):
        view = self._read()
        if (
            view.owner.sequence != 0
            or view.owner.context != self.api.llama_n_ctx_seq(self.context)
            or self._length() != len(view.tokens)
        ):
            raise RuntimeError("The native sequence and exact token ledger disagree")
        return view

    def size(self):
        self.api.llama_synchronize(self.context)
        return self.api.llama_state_seq_get_size(self.context, 0)

    def save(self, target: bytearray):
        view = (ct.c_uint8 * len(target)).from_buffer(target)
        return self.api.llama_state_seq_get_data(self.context, view, len(view), 0)

    def clear(self):
        self.api.llama_synchronize(self.context)
        if not self.api.llama_memory_seq_rm(self.memory, 0, -1, -1) or self._length() != 0:
            raise RuntimeError("Failed to clear the sequence, discard this context")
        self._record(())

    def restore(self, source: bytearray, base: Tokens):
        if self._length() != 0:
            raise RuntimeError("Cannot load into a live sequence")
        view = (ct.c_uint8 * len(source)).from_buffer(source)
        size = self.api.llama_state_seq_set_data(self.context, view, len(view), 0)
        self.api.llama_synchronize(self.context)
        if size != len(source) or self._length() != len(base):
            return 0
        self._record(base)
        return size

    def prime(self, suffix: Tokens):
        before = self.cursor()
        self._prefill(suffix)
        self.api.llama_synchronize(self.context)
        if self._length() != len(before.tokens) + len(suffix):
            raise RuntimeError("Incomplete history prefill")
        self._record(before.tokens + suffix)

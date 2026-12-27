from __future__ import annotations

import ctypes
import os


class TaskInfo(ctypes.Structure):
    _fields_ = [
        ("timing_and_memory", ctypes.c_uint64 * 6),
        ("policy_through_context_switches", ctypes.c_int32 * 9),
        ("thread_count", ctypes.c_int32),
        ("running_and_priority", ctypes.c_int32 * 2),
    ]


def threads():
    api = ctypes.CDLL(None, use_errno=True).proc_pidinfo
    api.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    info = TaskInfo()
    size = ctypes.sizeof(info)
    if api(os.getpid(), 4, 0, ctypes.byref(info), size) != size or info.thread_count < 1:
        raise OSError(ctypes.get_errno(), "Cannot read own task thread count")
    return info.thread_count

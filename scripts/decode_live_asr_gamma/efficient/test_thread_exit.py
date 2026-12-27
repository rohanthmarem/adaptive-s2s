from __future__ import annotations

import ctypes as ct
import json
import sys
from threading import Event, Thread
from time import monotonic
from unittest import TestCase, skipUnless

from decode_live_asr_gamma.efficient.thread_count import threads


def mach_count():
    lib = ct.CDLL(None)
    task = ct.c_uint.in_dll(lib, "mach_task_self_")
    ports = ct.POINTER(ct.c_uint)()
    count = ct.c_uint()
    if lib.task_threads(task, ct.byref(ports), ct.byref(count)):
        raise OSError("task_threads failed")
    try:
        for idx in range(count.value):
            if lib.mach_port_deallocate(task, ports[idx]):
                raise OSError("mach_port_deallocate failed")
    finally:
        size = ct.c_uint64(count.value * ct.sizeof(ct.c_uint))
        if lib.mach_vm_deallocate(task, ct.cast(ports, ct.c_void_p), size):
            raise OSError("mach_vm_deallocate failed")
    return count.value


def counts():
    return {"proc_pidinfo": threads(), "task_threads": mach_count()}


def demonstrate():
    lib = ct.CDLL(None)
    key = ct.c_ulong()
    entered, release, exited = Event(), Event(), Event()
    assigned = []

    @ct.CFUNCTYPE(None, ct.c_void_p)
    def destructor(_):
        entered.set()
        release.wait(2)
        exited.set()

    def worker():
        assigned.append(lib.pthread_setspecific(key, ct.c_void_p(1)))

    if lib.pthread_key_create(ct.byref(key), destructor):
        raise OSError("pthread_key_create failed")
    try:
        initial = counts()
        target = Thread(target=worker)
        target.start()
        target.join(timeout=1)
        alive = target.is_alive()
        if alive or assigned != [0] or not entered.wait(1):
            raise RuntimeError("Could not isolate native thread cleanup")
        held = counts()
        if exited.is_set():
            raise RuntimeError("Thread cleanup left its barrier early")
    finally:
        release.set()
        exited.wait(1)
        lib.pthread_key_delete(key)
    end = monotonic() + 1
    final = counts()
    while final != initial and monotonic() < end:
        Event().wait(0.002)
        final = counts()
    return {
        "python": sys.version.split()[0],
        "initial": initial,
        "python_thread_alive_after_join": alive,
        "while_native_cleanup_held": held,
        "after_native_exit": final,
    }


@skipUnless(sys.platform == "darwin" and sys.version_info[:2] == (3, 12), "CPython 3.12 on macOS")
class ThreadExitTest(TestCase):
    def test_python_join_precedes_native_exit(self):
        result = demonstrate()
        baseline = result["initial"]
        self.assertEqual(baseline["proc_pidinfo"], baseline["task_threads"])
        self.assertFalse(result["python_thread_alive_after_join"])
        self.assertEqual(result["while_native_cleanup_held"], {k: v + 1 for k, v in baseline.items()})
        self.assertEqual(result["after_native_exit"], baseline)


if __name__ == "__main__":
    print(json.dumps(demonstrate(), sort_keys=True))

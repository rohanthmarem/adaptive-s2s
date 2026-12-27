from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from threading import Event, Thread

from guard_spoken_reasoning import usage

from .thread_count import threads


def inspect():
    cmd = ["/bin/ps", "-M", "-p", str(os.getpid())]
    ready, done = Event(), Event()

    def hold():
        ready.set()
        done.wait(2)

    def compare():
        count = threads()
        output = subprocess.check_output(cmd, timeout=2, stdin=subprocess.DEVNULL)
        return {"in_process": count, "ps": len(output.splitlines()) - 1}

    before = compare()
    worker = Thread(target=hold)
    worker.start()
    try:
        ready.wait(1)
        during = compare()
    finally:
        done.set()
        worker.join()
    after = compare()
    events = []
    for _ in range(4):
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as child:
            own = usage(os.getpid()).resident_bytes
            error = None
            try:
                usage(child.pid)
            except OSError as exc:
                error = exc.errno
            alive = child.poll() is None
            child.communicate(timeout=2)
            events.append({"parent_rss": own, "errno": error, "child_alive": alive, "exit": child.returncode})
    info = Path(cmd[0]).stat()
    return {
        "before": before, "during": during, "after": after,
        "ps_setuid_root": bool(info.st_mode & stat.S_ISUID) and info.st_uid == 0,
        "ps_process_rusage": events,
    }


if __name__ == "__main__":
    result = inspect()
    print(result)
    path = Path("experiments/decode/live_asr/gamma/efficient/diagnosis.json")
    with path.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")

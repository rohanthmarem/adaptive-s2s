from __future__ import annotations

import os
import resource
import runpy
import subprocess
import sys
from pathlib import Path
from threading import Timer
from time import process_time

import decode_release_guard as guard


def known_upload(pid, owner, records):
    try:
        parent, rss, args = records[pid]
        launcher, _, pool = records[parent]
        _, _, command = records[launcher]
    except KeyError:
        return False
    uv = str(Path.home() / ".local/share/uv/tools/google-colab-cli/bin/python")
    cli = str(Path.home() / ".local/bin/colab")
    return (
        parent == owner
        and rss < 256 * 1024
        and args[:2] == [uv, cli]
        and "upload" in args[2:]
        and pool[:3] == [uv, cli + "-pool", "run"]
        and command[:4] == [".venv/bin/python", "-u", "-m", "scripts.run_v6_paths"]
    )


def with_uploader(check, owner):
    def competing():
        pid = check()
        if pid is None or "RELEASE_FOLD_PID" in os.environ:
            return pid
        snapshot = subprocess.check_output(
            ["ps", "-ww", "-p", f"{pid},{owner},{os.environ['WAKE_LAUNCHER']}", "-o", "pid=,ppid=,rss=,args="],
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        records = {}
        for line in snapshot.splitlines():
            n, parent, rss, *args = line.split()
            records[int(n)] = int(parent), int(rss), args
        if not known_upload(pid, owner, records):
            return pid if pid in records else check()
        os.environ["RELEASE_FOLD_PID"] = str(pid)
        try:
            return check()
        finally:
            del os.environ["RELEASE_FOLD_PID"]

    return competing


def run():
    guard.CAP_MIB = 96
    if os.environ.get("WAKE_UPLOADER"):
        guard.competing = with_uploader(guard.competing, int(os.environ["WAKE_UPLOADER"]))
    os.environ["WAKE_GUARD"] = str(os.getpid())
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    sys.path.insert(0, str(guard.ROOT))
    sys.argv.pop(0)
    target = Path(sys.argv[0]).resolve()
    permitted = ("scripts/decode_wake_", "tests/test_decode_wake", "out/decode/wake/")
    if not str(target.relative_to(guard.ROOT)).startswith(permitted) or target.suffix != ".py":
        raise SystemExit("Expected an offline wake replay or test")
    timeout = Timer(39, os._exit, args=(124,))
    timeout.daemon = True
    timeout.start()
    try:
        guard.run(lambda: runpy.run_path(str(target), run_name="__main__"))
    finally:
        timeout.cancel()
        print(guard.encode({"cpu_s": round(process_time(), 4)}), file=sys.stderr)


if __name__ == "__main__":
    run()

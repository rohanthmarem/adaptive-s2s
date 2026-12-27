import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime

from reasoning_direct_framed import AUTHORIZATION, END, ROOT, TEARDOWN_S, Study, registration, window
from reasoning_direct_headroom import Headroom
from reasoning_direct_native import Monitor, stable
from reasoning_direct_store import committed, file_hash, read, require


def qualify():
    require(sys.platform == "darwin" and sys.flags.no_site and ROOT == ROOT.cwd(), "Local Python -S only")
    window(datetime.now(UTC), END)
    study = Study()
    registration(study)
    rules = read(study.public(AUTHORIZATION))
    previous = study.public("dev_framed_2125_stop")
    committed(previous)
    require(file_hash(previous) == rules["previous_stop_sha256"]
            and file_hash(ROOT / "scripts/reasoning_direct_eligibility.py") == rules["eligibility_sha256"],
            "Wrong preflight or previous receipt")
    deadline = time.monotonic() + END.timestamp() - time.time() - TEARDOWN_S
    seconds = int(deadline - time.monotonic()) - 325
    require(seconds > 6, "Insufficient time for a fresh eligibility screen")
    with subprocess.Popen(["/usr/bin/vm_stat", "-c", str(seconds + 1), "1"], stdout=subprocess.PIPE,
                          stdin=subprocess.DEVNULL, text=True) as clock:
        try:
            for line in clock.stdout:
                if time.monotonic() >= deadline - 325:
                    break
                if not line.lstrip()[:1].isdigit():
                    continue
                watch = Monitor(deadline, Headroom("eligibility"))
                try:
                    stable(watch)
                except (ValueError, RuntimeError):
                    continue
                if deadline - time.monotonic() >= 325:
                    print(json.dumps({"eligible": watch.record["launch"]}), flush=True)
                    return
        finally:
            if clock.poll() is None:
                clock.terminate()
    raise SystemExit("Eligibility never held. No dispatch")


if __name__ == "__main__":
    qualify()
    os.execv(sys.executable, [sys.executable, "-B", "-S", "scripts/reasoning_direct_framed.py", "launch",
                             "--phase", "dev", "--until", END.isoformat(), "--dev-headroom"])

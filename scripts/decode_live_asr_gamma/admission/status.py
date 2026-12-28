from __future__ import annotations

import errno
import hashlib
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from decode_live_asr_encoder_cache import guard
from decode_live_asr_encoder_cache.continuation import StatusGuard


@contextmanager
def local_status(home, expected):
    command = shutil.which("colab-pool")
    if not command or hashlib.sha256(Path(command).read_bytes()).hexdigest() != expected:
        raise SystemExit("Unexpected local status command")
    home.mkdir(mode=0o700, exist_ok=False)
    accounts = home / ".config/colab-pool/accounts.json"
    accounts.parent.mkdir(parents=True)
    with accounts.open("x") as out:
        out.write("{}")
    with patch.dict(os.environ, {"HOME": str(home.resolve()), "PYTHONNOUSERSITE": "1"}):
        yield
    if accounts.read_bytes() != b"{}":
        raise SystemExit("Changed isolated account list")


class PreflightStatus(StatusGuard):
    def __init__(self, outer, policy, receipt):
        spec = {
            "free_inactive_gib": [policy["preflight_available_gib"]],
            "file_backed_gib": [policy["launch_file_backed_gib"]],
            "combined_mib": policy["max_mib"] - policy["cutoff_margin_mib"],
            "free_swap_mib": policy["swap_free_mib"],
            "stable_s": policy["stable_s"],
        }
        super().__init__(spec, outer.end, receipt)
        self.slot = outer.slot
        self.outer = outer

    def check(self):
        self.outer.require()
        self.low = min(self.low, self.outer.low)
        stamp = super().check()
        self.outer.low = self.low
        return stamp

    def status(self):
        read_usage = guard.usage

        def status_usage(pid):
            try:
                return read_usage(pid)
            except PermissionError as exc:
                if exc.errno not in (errno.EPERM, errno.EACCES):
                    raise
                self.record["status_permission_errno"] = exc.errno
                if exc.errno == errno.EACCES:
                    raise PermissionError(errno.EPERM, "Read-only status access denied") from exc
                raise

        with patch.object(guard, "usage", status_usage):
            super().status()

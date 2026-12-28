from __future__ import annotations

import errno
import hashlib
import os
import resource
import subprocess
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from decode_live_asr_encoder_cache import guard
from decode_live_asr_encoder_cache.continuation import RESERVE

from .run import offline, schedule, validate_slot
from .status import PreflightStatus, local_status


class AdmissionStatusTest(unittest.TestCase):
    def test_status_home_has_no_accounts_and_is_restored(self):
        before = dict(os.environ)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "status"
            script.write_bytes(b"fake")
            with patch("shutil.which", return_value=str(script)):
                with self.assertRaises(SystemExit), local_status(root / "bad", "invalid"):
                    self.fail()
                with local_status(root / "local", hashlib.sha256(b"fake").hexdigest()):
                    self.assertEqual(Path.home(), (root / "local").resolve())
                    self.assertEqual((Path.home() / ".config/colab-pool/accounts.json").read_bytes(), b"{}")
        self.assertEqual(os.environ, before)

    def sample(self, error, out="70 70 32 S", status=0, members=None, exited=None):
        monitor = PreflightStatus.__new__(PreflightStatus)
        monitor.record = {"status_peak_bytes": 64}
        monitor.check = Mock()
        monitor.members = Mock(return_value=[70], side_effect=members)
        proc = SimpleNamespace(pid=70, poll=lambda: exited)
        with (
            patch.object(guard.Guard, "status", lambda self: self.measure_group(proc)),
            patch.object(guard, "usage", side_effect=error),
            patch("resource.getrusage", return_value=SimpleNamespace(ru_maxrss=0)),
            patch("subprocess.run", return_value=SimpleNamespace(stdout=out, returncode=status)) as ps,
        ):
            monitor.status()
        if ps.called:
            self.assertEqual(ps.call_args.args[0], ["/bin/ps", "-p", "70", "-o", "pid=,pgid=,rss=,state="])
            self.assertEqual(ps.call_args.kwargs["stdin"], subprocess.DEVNULL)
            self.assertGreater(ps.call_args.kwargs["timeout"], 0)
        return monitor.record

    def test_ps_only_for_read_only_status_denials(self):
        for number in (errno.EPERM, errno.EACCES):
            stats = self.sample(PermissionError(number, "denied"))
            self.assertEqual(stats["status_permission_errno"], number)
            self.assertEqual(stats["status_monitor"]["ps_calls"], 1)
            self.assertEqual(stats["status_peak_bytes"], RESERVE + 32 * 1024)
        with self.assertRaises(OSError):
            self.sample(OSError(errno.EIO, "unexpected"))

    def test_reaped_child_is_distinct_from_missing_rss(self):
        stats = self.sample(PermissionError(errno.EPERM, ""), exited=0)
        self.assertEqual(stats["status_monitor"]["ps_calls"], 0)
        stats = self.sample(PermissionError(errno.EPERM, ""), "", 1, [[70], [70], [70], []])
        self.assertEqual(stats["status_monitor"]["reaped"], 1)
        for out in ("70 70 0 S", "70 71 32 S", "71 70 32 S", "", "70 70 5 S\n70 70 5 S"):
            with self.subTest(out=out), self.assertRaises(SystemExit):
                self.sample(PermissionError(errno.EPERM, ""), out)

    def test_interleaved_status_and_supervisor_keep_one_swap_low(self):
        pages = 6 * 2**30 // resource.getpagesize()
        vm = SimpleNamespace(free=pages, inactive=pages, remaining=[0, 0, 0, 8, 0, pages])
        sample = SimpleNamespace(used=42, free=900, pressure=1, time=5)
        outer = SimpleNamespace(
            end=datetime.now(UTC) + timedelta(minutes=1), require=Mock(), low=45,
            slot=SimpleNamespace(sample=lambda: sample, memory=SimpleNamespace(stats=vm)),
        )
        limits = {
            "preflight_available_gib": 9.9, "launch_file_backed_gib": 4.9, "max_mib": 2048,
            "cutoff_margin_mib": 32, "swap_free_mib": 800, "stable_s": 10,
        }
        with patch.object(guard, "Slot"):
            monitor = PreflightStatus(outer, limits, {})
        self.assertEqual(monitor.check(), 5)
        self.assertEqual(outer.low, 42)
        outer.low = 41
        with self.assertRaisesRegex(SystemExit, "swap_change"):
            monitor.check()

    def test_unauthorized_or_expired_study_cannot_start(self):
        now = datetime(2026, 12, 28, 16, tzinfo=UTC)
        times = [now.isoformat(), (now + timedelta(seconds=420)).isoformat()]
        grant = {"stage": "census", "protocol": "frozen", "host_clear": True, "approved_utc": times}
        self.assertEqual(validate_slot(grant, "frozen", now), times)
        self.assertEqual(schedule("census"), [(-1, "zero")])
        with self.assertRaises(ValueError):
            schedule("build")
        for changed in (
            {"stage": "pilot"}, {"host_clear": False}, {"protocol": "different"},
            {"approved_utc": [times[0], (now + timedelta(seconds=421)).isoformat()]},
        ):
            with self.assertRaises(SystemExit):
                validate_slot(grant | changed, "frozen", now)
        for at in (now - timedelta(microseconds=1), now + timedelta(seconds=420)):
            with self.assertRaises(SystemExit):
                validate_slot(grant, "frozen", at)

    def test_prior_journals_and_other_corpora_stay_closed(self):
        offline("open", ("out/decode/live_asr/gamma/admission/work/census/zero.json",))
        for forbidden in (
            "out/decode/live_asr/gamma/width_recovery/work/first/zero.json",
            "corpus/held/out", "foo/hcrc", b"map_task", "ICSI",
        ):
            with self.assertRaises(PermissionError):
                offline("open", (forbidden,))
        with self.assertRaises(PermissionError):
            offline("socket.connect", ())

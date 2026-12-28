from __future__ import annotations

import json
import sys
from pathlib import Path

from . import __main__ as pilot
from . import streaming
from .analysis import valid
from .host import Watch
from .isa import instructions, text_range

FIRST = Path("experiments/decode/kernels")
ROOT = FIRST / "k1b"
BUILD = Path("out/decode/kernels/k1b")
REGISTRATION = "a0d0741a3dda64fd95c63fab1b1409adf4401f11d546a5d6bc22d439af80d9a8"
FAILURE = "488f02a2c918bf0cc94144661d21e7e70a4681bef1f1eece719e17422c4b528e"
STATIC = ["/usr/bin/otool", "-tvVj", "-p", "__Z15streaming_bytesv", str(BUILD / "pilot")]


def verify_plan(spec):
    valid(pilot.digest(FIRST / "protocol.json") == REGISTRATION, "changed_K1_registration")
    valid(pilot.digest(FIRST / "result.json") == FAILURE, "changed_K1_failure")
    first = json.loads((FIRST / "protocol.json").read_bytes())
    failed = json.loads((FIRST / "result.json").read_bytes())
    case = failed["guard"]["processes"]["pilot"]
    valid(failed["protocol_sha256"] == REGISTRATION and failed["eligible"] is None and
          failed["stage"] == "pilot" and failed["stop"] == "pilot_failed" and
          case["exit"] == -4 and case["completed_cases"] == 0 and case["last_stage"] == "cpu 1 1 1",
          "unexpected_K1_outcome")
    pins = spec["continuation"]["binaries"]
    expected = {}
    for stage, args in first["build"].items():
        expected[args[-1]] = failed["objects"][stage]["sha256"]
        args[:] = [value.replace("out/decode/kernels/k1/", "out/decode/kernels/k1b/") for value in args]
    valid(expected == pins, "binary_pins")
    sme = first["build"]["sme"]
    sme[sme.index("-march=armv9.2-a+sme")] = "-mcpu=apple-m4"
    for key in first:
        if key in {"id", "utc", "controllers", "command", "init_output", "aggregate"}:
            continue
        if key == "source_sha256":
            valid(first[key].items() <= spec[key].items(), "K1_source_changed")
        else:
            valid(spec[key] == first[key], "K1_invariant_" + key)
    valid(spec["continuation"]["audit_command"] == STATIC, "audit_command")
    return pins


class Continuation(Watch):
    def __init__(self, spec, deadline, record):
        super().__init__(spec, deadline, record)
        self.pins = verify_plan(spec)
        self.audited = False

    def preflight(self):
        super().preflight()
        for path, digest in self.pins.items():
            self.check()
            valid(not Path(path).is_symlink() and pilot.digest(path) == digest, "changed_K1_artifact")
        self.record["original_binary_count"] = len(self.pins)
        self.record["audit_self_checks"] = streaming.self_check()
        self.check()

    def measure(self, proc, stage):
        super().measure(proc, "ps" if stage == "disassembly" else stage)

    def capture(self, stage, command, timeout):
        if stage == "pilot":
            valid(self.audited and pilot.digest(command[0]) == self.record["audited_sha256"], "missing_audit")
        output, errors = super().capture(stage, command, timeout)
        if stage in {"sme", "compile", "link", "disassembly"} and errors.strip():
            self.record["diagnostic"] = errors.strip()[:500]
            raise SystemExit(stage + "_diagnostic")
        return output, errors

    def verify_remote(self, stage):
        if stage == "ps_final":
            path = BUILD / "pilot"
            digest = pilot.digest(path)
            self.record["audit_started"] = True
            out, _ = self.capture("disassembly", STATIC, 5)
            image = path.read_bytes()
            at, size = text_range(image)
            expected = instructions(image, self.check)["umopa"]
            evidence = streaming.audit(out, image[at:at + size], expected)
            valid(pilot.digest(path) == digest, "changed_during_audit")
            self.record.update(audited_sha256=digest, streaming_audit=evidence)
            print("static preflight", self.record["audit_self_checks"], evidence, digest, flush=True)
            self.audited = True
        return super().verify_remote(stage)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("one_registered_digest_required")
    pilot.ROOT = ROOT
    pilot.PROTOCOL = ROOT / "protocol.json"
    pilot.BUILD = BUILD
    pilot.Watch = Continuation
    pilot.run()

from __future__ import annotations

import argparse
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

import decode_live_asr_panel as panel
import decode_live_asr_study as first
from spoken_reasoning import digest

from .. import design as d
from .. import receipts, report

ROOT = d.DIR / "recovery"
PLAN = ROOT / "protocol.json"
SEAL = ROOT / "implementation.json"
SPEC = panel.read(PLAN)
LIMITS = SPEC["resource"]
PHASES = (d.HELD, d.EXTERNAL)
CHOSEN = SPEC["rules"]["candidate"]
INTERRUPTION = d.receipt(d.HELD, 0, CHOSEN).with_suffix(".interrupted.json")


def window(phase):
    return tuple(datetime.fromisoformat(t) for t in SPEC["slots"][phase])


def authorize(phase):
    start, end = window(phase)
    if not start <= datetime.now(UTC) < end:
        raise SystemExit("Outside replication slot")
    os.environ[first.PREFIX + "FROM"] = start.isoformat()
    os.environ[first.PREFIX + "UNTIL"] = end.isoformat()


def retained(phase, block, arm):
    return phase == d.HELD and block == 0 and arm in d.CONTROLS


def path(phase, block, arm):
    if retained(phase, block, arm):
        return d.receipt(phase, block, arm)
    return ROOT / phase / f"{block}_{arm}.jsonl"


def prior():
    previous = SPEC["prior"]
    failure = SPEC["failed_attempt"]
    if (
        digest(d.SEAL) != previous["implementation_sha256"]
        or digest(d.result(d.DEV)) != previous["development_sha256"]
        or digest(INTERRUPTION) != failure["interrupted_sha256"]
        or d.receipt(d.HELD, 0, CHOSEN).exists()
        or d.result(d.HELD).exists()
        or d.result(d.EXTERNAL).exists()
    ):
        raise ValueError("Changed pre-replication evidence")
    marker = panel.read(INTERRUPTION)
    if (
        (marker["status"], marker["stage"], marker["arm"], marker["block"]) != (-9, d.HELD, CHOSEN, 0)
        or marker["stop"] != failure["reason"]
        or marker["elapsed_s"] != failure["elapsed_s"]
        or marker["min_available_gib"] != failure["min_available_gib"]
    ):
        raise ValueError("Unrecognized aborted attempt")
    for arm in d.CONTROLS:
        if digest(d.receipt(d.HELD, 0, arm)) != previous["0_" + arm]:
            raise ValueError("Changed first-read control")
        receipts.load(d.HELD, 0, arm)
    if report.verify(d.DEV)["selected"] != CHOSEN:
        raise ValueError("Changed development choice")


def inventory():
    prior()
    sources, hcrc_pins = d.hcrc.roots()
    public = panel.read(d.hcrc.DATA)
    original = panel.read(panel.DATA)
    whisper = (
        Path.home()
        / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots"
        / original["whisper"]["revision"]
    )
    files = [
        PLAN,
        d.SEAL,
        panel.SEAL,
        panel.DATA,
        panel.assets.PINS,
        d.hcrc.DATA,
        d.hcrc.PROTOCOL,
        d.exposure.OUT,
        d.exposure.sources.TARGET,
        d.result(d.DEV),
        INTERRUPTION,
        *(d.receipt(d.HELD, 0, name) for name in d.CONTROLS),
        *Path("scripts/decode_live_asr_gamma/recovery").glob("*.py"),
        *Path("tests/test_decode_live_asr_gamma/recovery").glob("test_*.py"),
    ]
    return {
        "files": {str(f): digest(f) for f in files},
        "whisper": {
            name: digest(whisper / name)
            for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
        },
        "moonshine": panel.read(panel.assets.PINS),
        "ami_sources": original["data"],
        "gamma_sources": panel.read(d.exposure.OUT)["paths"],
        "hcrc_metadata": hcrc_pins,
        "hcrc_train_dev_wav": {r["meeting"]: sources[r["meeting"]]["sha256"] for r in public["rows"]},
        "prior_development_outputs": panel.read(d.result(d.DEV))["files"],
        "runtime": d.implementation(),
    }


def confirm():
    if inventory() != panel.read(SEAL):
        raise ValueError("Changed replication inputs or code")


def stop_reason(available, pressure, swap_free, growth, peak, remaining):
    if pressure != LIMITS["pressure"]:
        return "pressure"
    if available < LIMITS["available_gib"] or swap_free < LIMITS["swap_free_mib"]:
        return "headroom"
    if growth > LIMITS["swap_growth_mib"]:
        return "swap_growth"
    if peak >= (LIMITS["max_mib"] - LIMITS["cutoff_margin_mib"]) * first.MIB:
        return "memory_cap"
    if remaining < 3:
        return "deadline"
    return None


class Guard(first.Guard):
    def observe(self, peak=0):
        sample = self.slot.sample()
        self.slot.minimum_gb = min(self.slot.minimum_gb, sample.available)
        self.slot.minimum_swap_mib = min(self.slot.minimum_swap_mib, sample.free)
        self.low = min(self.low, sample.used)
        self.growth = max(self.growth, sample.used - self.low)
        self.max_level = max(self.max_level, sample.pressure)
        return stop_reason(sample.available, sample.pressure, sample.free, self.growth, peak, self.remaining)

    def start(self):
        status = subprocess.run(
            ["colab-pool", "status"],
            capture_output=True,
            timeout=15,
            text=True,
            stdin=subprocess.DEVNULL,
            check=True,
        ).stdout
        available = re.search(r"Memory:\s*([\d.]+) GB available", status)
        if not available or float(available[1]) < LIMITS["available_gib"]:
            raise SystemExit("Insufficient headroom before replication")
        self.require()
        print(
            "preflight",
            available[1],
            self.slot.minimum_gb,
            self.slot.minimum_swap_mib,
            self.max_level,
            flush=True,
        )
        begin = monotonic()
        with subprocess.Popen(
            ["vm_stat", "-c", "14", "1"], text=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
        ) as events:
            try:
                for line in events.stdout:
                    if line.strip() and line.lstrip()[0].isdigit():
                        self.require()
                        if monotonic() - begin >= LIMITS["stable_s"]:
                            return
            finally:
                if events.poll() is None:
                    events.terminate()
        raise SystemExit("Incomplete stability check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("seal", "check"))
    args = parser.parse_args()
    d.inputs(d.HELD)
    d.inputs(d.EXTERNAL)
    if args.action == "seal":
        panel.freeze(SEAL, inventory())
    else:
        confirm()
        print("verified", digest(SEAL))

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import subprocess
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .bundle import CPP, MODES, ROOT, digest
from .guard import THREAD_LIMITS, Slot
from .measure import Ledger, choose
from .study import RESULTS, canonical, checksum, code_hashes, persist, protocol, schedule


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stdin=subprocess.DEVNULL, text=True, timeout=8).strip()


def terminate(signum, frame):
    raise SystemExit("Stopping supervised synthesis")


def committed(file):
    current = file.read_text().strip()
    if current != git("show", "HEAD:" + str(file.relative_to(ROOT))):
        raise ValueError(f"Commit {file.name} before continuing")
    return json.loads(current)


def pool():
    raw = subprocess.run(["colab-pool", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         text=True, timeout=15, check=True).stdout
    for line in raw.splitlines():
        if line.startswith(("  Memory", "  mac ", "  vm ")):
            print("|".join(line.split("|")[:2]), flush=True)


def worker(slot, directory, bundles, label, **job):
    directory.mkdir()
    persist(directory / "job.json", dict(bundles=str(bundles), **job))
    slot.run(label, directory)


def single(slot, work, label, **job):
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        directory = Path(scratch) / label
        worker(slot, directory, work / "bundles", label, **job)
        output = directory / "metrics.json"
        return json.loads(output.read_text()) if output.is_file() else None


def build(slot, work, arms):
    bundles = work / "bundles"
    if not bundles.exists():
        single(slot, work, "build", kind="build", modes=arms)
        print("Offline build", slot.history[-1], flush=True)
    details = {}
    for arm in arms:
        manifest = json.loads((bundles / arm / "manifest.json").read_text())
        if manifest["mode"] != arm or manifest["source_sha256"] != digest(CPP):
            raise ValueError("Unexpected bundle source")
        details[arm] = manifest
    single(slot, work, "verify", kind="verify", modes=arms)
    return details


def trial(slot, work, split, arms, selection, identity):
    blocks = [*schedule(split, selection), None]
    ledger = Ledger(split, arms)
    save = work / (split + ".checkpoint")
    first = 0
    earlier_slots = []
    if save.exists():
        snapshot = json.loads(save.read_text())
        if snapshot["identity"] != identity:
            raise RuntimeError("Cannot mix checkpoints from different builds or plans")
        ledger.__dict__.update(snapshot["measurements"])
        earlier_slots = snapshot["slots"]
        first = snapshot["completed"]
    for i, block in enumerate(blocks[first:], first):
        ordered = block.arms if block else ("control", *arms)
        with tempfile.TemporaryDirectory(dir=work) as scratch:
            directories = {arm: Path(scratch) / arm for arm in ordered}
            for arm, target in directories.items():
                inputs = dict(kind="block", split=split, **asdict(block)) if block else dict(kind="cancel")
                worker(slot, target, work / "bundles", f"{split}_{i}_{arm}", arm=arm, **inputs)
            ledger.collect(directories, block)
        data = dict(identity=identity, completed=i + 1, measurements=vars(ledger),
                    slots=[*earlier_slots, slot.summary()])
        temporary = save.with_suffix(".next")
        temporary.write_text(canonical(data))
        temporary.replace(save)
        print(f"{split} {i+1}/{len(blocks)} matched blocks ({data['slots'][-1]['elapsed_s']} s)", flush=True)
    return ledger.report(), earlier_slots


def study(slot, work, split, source, previous):
    choice = previous["selected"] if previous else None
    arms = (choice,) if previous else MODES
    bundles = build(slot, work, arms)
    if previous and bundles[choice] != previous["bundles"][choice]:
        raise ValueError("The selected bundle differs from the frozen one")
    probe = None
    if not previous:
        probe = single(slot, work, "probe", kind="probe", arm=arms[0])
        print("Native operators", probe, flush=True)
    state = dict(
        protocol_sha256=checksum(protocol()), code_sha256=source, bundles=bundles, split=split,
        development_sha256=checksum(previous) if previous else None,
    )
    output, earlier_slots = trial(slot, work, split, arms, choice, checksum(state))
    if code_hashes() != source:
        raise RuntimeError("Implementation changed during measurement")
    report = dict(
        **state, **output, kernel_tests=probe, slots=[*earlier_slots, slot.summary()],
        source_commit=git("log", "-1", "--format=%H", "--", *source),
        macos=platform.mac_ver()[0], architecture=platform.machine(),
        chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True,
                                     stdin=subprocess.DEVNULL, timeout=3).strip(),
        versions={k: version(k) for k in ("numpy", "onnxruntime", "kokoro-onnx")},
        finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    persist(RESULTS / (split + ".json"), report)
    print("Selected", output["selected"], flush=True)
    for arm, result in output["estimates"].items():
        print(arm, result["decision"], {k: v["ratio"] for k, v in result["warm"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Offline Accelerate synthesis crossover")
    parser.add_argument("action", choices=["register", "development", "reserved", "build"])
    parser.add_argument("--until", type=datetime.fromisoformat)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    registration = RESULTS / "protocol.json"
    if args.action == "register":
        RESULTS.mkdir(parents=True, exist_ok=True)
        persist(registration, protocol())
        print(digest(registration))
        return
    if args.work is None or args.until is None or args.until.tzinfo is None:
        parser.error("Supply a private scratch path and an explicit cutoff including time zone")
    if (args.action == "build") != bool(args.mode):
        parser.error("Use --mode only for a standalone build")
    work = args.work.expanduser().resolve()
    if work.is_relative_to(ROOT):
        parser.error("Keep scratch artifacts outside the checkout")
    if args.action != "build" and (RESULTS / (args.action + ".json")).exists():
        raise SystemExit("Refusing to overwrite a completed crossover")
    if committed(registration) != protocol():
        raise SystemExit("Protocol changed")
    source = code_hashes()
    git("ls-files", "--error-unmatch", "--", *source)
    if git("diff", "--name-only", "HEAD", "--", *source):
        raise SystemExit("Commit the implementation before the crossover")
    previous = None
    if args.action == "reserved":
        previous = committed(RESULTS / "development.json")
        if (not previous["selected"] or choose(previous["estimates"]) != previous["selected"]
                or previous["code_sha256"] != source or previous["protocol_sha256"] != checksum(protocol())):
            raise SystemExit("No eligible locked candidate or implementation changed")
    os.environ.update(dict.fromkeys(THREAD_LIMITS, "1"))
    signal.signal(signal.SIGTERM, terminate)
    os.setpriority(os.PRIO_PROCESS, 0, 10)
    pool()
    home = work / "home"
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    slot = Slot(args.until, home)
    slot.preflight()
    if args.action == "build":
        print(build(slot, work, (args.mode,)))
        print(f"INKLING_KOKORO_CPU={work / 'bundles' / args.mode}")
        return
    study(slot, work, args.action, source, previous)


if __name__ == "__main__":
    main()

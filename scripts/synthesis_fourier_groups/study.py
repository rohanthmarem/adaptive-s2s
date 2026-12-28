from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DESIGN = ROOT / "experiments/synthesis/fourier_groups/design.json"
PROPOSAL = json.loads(DESIGN.read_text())
PILOT = PROPOSAL["pilot"]
BASE = (ROOT / PROPOSAL["artifact"]).parent
INTERRUPTS = ROOT / "scripts/synthesis_fourier_bundle/validation.json"
DISRUPTION = json.loads(INTERRUPTS.read_text())["disruption"]
CASES = PILOT["synthetic_inputs_voice_style_text"]
START = datetime.fromisoformat("2026-12-28T03:12:00+00:00")
END = datetime.fromisoformat("2026-12-28T03:25:00+00:00")
WORK = ROOT / "out/synthesis/fourier-groups-pilot"
TEST = ROOT / "tests/test_synthesis_fourier_groups.py"
ARMS = ("A", "B", "C")


def encode(data):
    return (json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def checksum(data):
    return hashlib.sha256(encode(data)).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def persist(path, data):
    with path.open("xb") as stream:
        stream.write(encode(data))


def jobs():
    for i, order in enumerate(PILOT["block_order"]):
        positions = [(i + 1 + j) % len(CASES) for j in range(len(CASES))]
        for arm in order:
            yield f"{i}-{arm}", dict(kind="timing", block=i, arm=arm, cold=i, positions=positions)
    for arm in ARMS:
        yield f"trace-{arm}", dict(kind="trace", arm=arm, positions=list(range(len(CASES))))
    for arm in PILOT["cancellation"]["arms"]:
        yield f"interrupt-{arm}", dict(kind="interrupt", arm=arm)
    yield "inflight-C", dict(kind="inflight", arm="C")


def sources():
    dependencies = (
        "scripts/build_synthesis_cpu.py", "scripts/synthesis_cpu.cpp", "scripts/synthesis_fast/bundle.py",
        "scripts/synthesis_fast/guard.py", "scripts/synthesis_fourier/guard.py", "scripts/synthesis_fourier/overlap.cpp",
        "experiments/synthesis/fourier/protocol.json", "scripts/synthesis_margin/normalization.cpp",
        "src/adaptive_s2s/tts.py", "src/adaptive_s2s/types.py", "src/adaptive_s2s/config.py", "src/adaptive_s2s/textutil.py",
        "src/inkling_duplex/speech.py", "src/inkling_duplex/synthesis_fourier.py",
    )
    files = [DESIGN, INTERRUPTS, TEST, *sorted(HERE.glob("*.py")), HERE / "groups.cpp"]
    files += [ROOT / name for name in dependencies]
    return {str(file.relative_to(ROOT)): digest(file) for file in files}


def seal(panel, identity):
    expected = dict(jobs())
    if set(expected) != {path.name for path in panel.iterdir()}:
        raise ValueError("Incomplete or extra pilot process")
    hashes = {}
    for name, job in expected.items():
        folder = panel / name
        if folder.is_symlink() or {item.name for item in folder.iterdir()} != {"job.json", "record.json"}:
            raise ValueError(f"Unexpected files for {name}")
        request = folder / "job.json"
        if digest(request) != checksum(job | dict(identity=identity)):
            raise ValueError(f"Changed reservation {name}")
        hashes[name] = [digest(request), digest(folder / "record.json")]
    return dict(sha256=checksum(hashes), jobs=len(expected), identity=identity)

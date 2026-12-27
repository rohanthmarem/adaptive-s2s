import argparse
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "c0b064042c03b7ccb0fb00c2ccc3b8caf2e57d37"
OUT = Path("out/policy_reply_pilot")
PAIRED = Path("experiments/policy/spoken/paired")


def snapshot(folder, acoustic):
    paths = {
        "scripts/policy_reply_pilot", "scripts/policy_spoken_question/__init__.py", "scripts/reasoning_branch_tokens.py",
        "src/inkling_duplex", "src/adaptive_s2s", "experiments/reasoning/maptask_split.json",
        "experiments/policy/spoken/protocol.json", str(PAIRED),
    }
    lock = json.loads((ROOT / PAIRED / "lock.json").read_bytes())
    paths.update(p for p in lock["source"] if p.startswith("scripts/") and not p.startswith("scripts/policy_reply_pilot/"))
    content = subprocess.check_output(["git", "archive", REVISION, "--", *sorted(paths)], cwd=ROOT, timeout=10)
    with tarfile.open(mode="r:", fileobj=io.BytesIO(content)) as archive:
        for member in archive:
            if member.isfile() and member.name.endswith((".py", ".json")):
                archive.extract(member, folder, filter="data")
    for name in ("analysis.json", "lock.json", "protocol.json"):
        if (folder / PAIRED / name).read_bytes() != (ROOT / PAIRED / name).read_bytes():
            raise ValueError("Different published pairing or analysis protocol")
    files = [OUT / "train.jsonl", OUT / "paired_training.json", Path("out/decode/models/Inkling-2-Mini-UD-Q2_K_XL.gguf")]
    if acoustic:
        files.append(OUT / "heard.jsonl")
    for path in files:
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(ROOT / path)


def replay(folder, acoustic, verify):
    sys.path[:0] = [str(folder / name) for name in ("", "scripts", "src")]
    from policy_reply_pilot import ROOT as bound, read, save, sha
    from policy_reply_pilot.__main__ import METHOD, implementation, preflight

    if bound != folder or implementation() != read(METHOD):
        raise ValueError("Use a fresh process with the frozen implementation")
    result = preflight(acoustic)
    output = ROOT / PAIRED / ("acoustic.json" if acoustic else "inventory.json")
    if verify:
        if result != read(output):
            raise ValueError("Different aggregate result")
    else:
        save(output, result)
    print(REVISION, output.name, sha(output))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("score", "verify"))
    parser.add_argument("--acoustic", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / OUT) as work:
        folder = Path(work)
        snapshot(folder, args.acoustic)
        replay(folder, args.acoustic, args.operation == "verify")


if __name__ == "__main__":
    main()

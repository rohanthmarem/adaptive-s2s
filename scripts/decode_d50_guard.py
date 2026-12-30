from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HERE = Path("out/decode/d50")
GUARD = Path("out/encoder_v6/voice_lane30.py")
SEAL = Path("experiments/decode/d50")


def committed(name):
    path = SEAL / name
    data = path.read_bytes()
    if data != subprocess.check_output(["git", "show", "HEAD:" + str(path)], stdin=subprocess.DEVNULL):
        raise ValueError("Uncommitted D50 evidence")
    return data


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def admit():
    if HERE.resolve() != ROOT / HERE or (HERE.exists() and any(HERE.iterdir())):
        raise ValueError("Expected a fresh D50 location")
    raw, native = committed("plan.json"), json.loads(committed("native.json"))
    protocol = committed("protocol.json")
    policy = json.loads(protocol)
    sources = json.loads(raw)["sources"]
    if (os.environ.get("MLX_ENABLE_TF32") != "0" or "mlx" in sys.modules
            or native["study"] != "D50" or native["protocol_sha256"] != hashlib.sha256(protocol).hexdigest()
            or native["graph_sha256"] != {v: policy[k]["graph_sha256"]
                                          for v, k in (("control", "control"), ("tiles", "treatment"))}
            or sources[str(GUARD)] != "1b95962f963c899d7579ca59613daeb122a6895df35f2eecaa433ff75c234f16"
            or any(digest(Path(name)) != expected for name, expected in sources.items())
            or native["plan_sha256"] != hashlib.sha256(raw).hexdigest()
            or native["dylib_sha256"] != digest(Path("out/decode/d50-native/synthesis.dylib"))
            or native["cases"] != 20 or native["matched_outputs"] != 40):
        raise ValueError("Changed D50 prerequisite")


def main():
    os.chdir(ROOT)
    if sys.argv[1:] != ["pace"]:
        raise SystemExit("Expected pace")
    admit()
    sys.path[:0] = [str(GUARD.parent.absolute()), str(ROOT / "scripts")]
    import voice_lane30 as guard

    if Path(guard.__file__).resolve() != GUARD.absolute() or guard.LIMIT != 6144:
        raise ValueError("Changed D48 guard")

    def command(mode):
        return [".venv/bin/python", "-B", "-u", "-m", "scripts.decode_d50", "--file", str(guard.SOURCE),
                "--out", str(HERE / mode)]

    guard.HERE = HERE
    guard.command = command
    guard.main()


if __name__ == "__main__":
    main()

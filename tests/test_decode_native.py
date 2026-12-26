import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("clang++"), reason="Native gate tests need clang++")
def test_native_gate(tmp_path):
    binary = tmp_path / "gate"
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Iscripts",
            "tests/decode_native_gate.cpp",
            "-o",
            binary,
        ],
        cwd=ROOT,
        check=True,
        timeout=30,
    )
    subprocess.run([binary], check=True, timeout=5)

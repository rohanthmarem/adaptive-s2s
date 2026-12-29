from __future__ import annotations

import ctypes
import hashlib
import json
import os
import stat
import sys
from array import array
from datetime import UTC, datetime
from pathlib import Path


def main():
    if len(sys.argv) != 5 or not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode:
        raise SystemExit("isolated_probe_only")
    root = Path("experiments/decode/qwen_conv/d17") / sys.argv[1]
    plan = (root / "protocol.json").read_bytes()
    spec = json.loads(plan)
    start, end = map(datetime.fromisoformat, spec["utc"])
    attempt = json.loads((root / "attempt.json").read_bytes())
    path = Path(spec["library"])
    info = path.lstat()
    if (
        sys.argv[1] not in ("checks", "audit", "warm", "cold") or not start <= datetime.now(UTC) < end
        or not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022
        or hashlib.sha256(path.read_bytes()).hexdigest() != sys.argv[3]
        or hashlib.sha256(plan).hexdigest() != sys.argv[2] or attempt["protocol_sha256"] != sys.argv[2]
        or attempt["supervisor"] != os.getppid() or os.getppid() != int(sys.argv[4])
        or os.getpgrp() != os.getpid() or (root / "result.json").exists()
    ):
        raise SystemExit("invalid_probe_source")
    library = ctypes.CDLL(str(path.resolve(strict=True)))
    library.d16_support.argtypes = []
    library.d16_support.restype = ctypes.c_int
    width = library.d16_support()
    if width != 64:
        raise SystemExit("unsupported_hardware")
    project = library.d16_linear
    project.restype = ctypes.c_int
    project.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 4
    rows, depth, cols = 17, 1024, 512
    x = array("H", (0x3C00 + (i * 29 + j) % 1023 for i in range(rows) for j in range(depth)))
    w = array("H", [0]) * (depth * cols)
    y = array("H", [0x7C00]) * (rows * cols + 32)
    work = array("f", [0.0]) * ((32 + 128) * depth + 32 * 128 + 2048)
    indices = [(j * 179 + j // 16) % depth for j in range(cols)]
    for j, slot in enumerate(indices):
        w[j * depth + slot] = 0x3C00
    args = x.buffer_info()[0], w.buffer_info()[0], y.buffer_info()[0] + 32, work.buffer_info()[0]
    if project(*args, len(work) - 1, rows, depth, cols) != 2:
        raise SystemExit("undersized_workspace")
    if project(*args, len(work), rows, depth, cols):
        raise SystemExit("unsupported_projection")
    if any(v != 0x7C00 for v in y[:16] + y[-16:]):
        raise SystemExit("guard_words")
    for i in range(rows):
        if any(y[16 + i * cols + j] != x[i * depth + col] for j, col in enumerate(indices)):
            raise SystemExit("projection_mismatch")
    print(json.dumps(dict(width=width, exact=True, cells=rows * cols, sha256=sys.argv[3])))


if __name__ == "__main__":
    main()

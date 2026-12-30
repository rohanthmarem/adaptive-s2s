import json
import re

from scripts import policy_sina_common as common


RATE = 16000
TICK = 1280
DIRECTORY = common.WORK / "pcm"
INDEX = common.WORK / "pcm.json"
LOCK = "input.json"


def totals(rows):
    return {
        "records": len(rows),
        "samples": sum(n for _, n in rows),
        "ticks": sum((n + TICK - 1) // TICK for _, n in rows),
    }


def validate(index, expected):
    if not isinstance(index, list) or not index:
        raise ValueError("Missing P75 PCM index")
    rows = []
    for entry in index:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError("Unexpected P75 index fields")
        uid, size = entry
        if (
            not isinstance(uid, str) or not re.fullmatch("[0-9a-f]{64}", uid)
            or (rows and uid <= rows[-1][0])
            or type(size) is not int or not 1 < size <= 8 << 20
        ):
            raise ValueError("Invalid or unordered P75 PCM record")
        rows.append((uid, size))
    if totals(rows) != expected:
        raise ValueError("P75 index totals mismatch")
    return tuple(rows)


def manifest():
    receipt, _ = common.receipt(LOCK)
    for name, pin in common.sources(__file__).items():
        if receipt["sources"].get(name) != pin:
            raise ValueError("P75 PCM reader changed")
    if receipt["stage"] != "blind_pcm" or receipt["sample_rate"] != RATE or receipt["dtype"] != "<f4":
        raise ValueError("Unexpected P75 input contract")
    rows = validate(json.loads(common.checked(INDEX, receipt["manifest_sha256"])), receipt["totals"])
    if DIRECTORY.is_symlink() or {f.name for f in DIRECTORY.iterdir()} != {uid + ".f32" for uid, _ in rows}:
        raise ValueError("P75 PCM inventory mismatch")
    return rows


def read(path, uid, size):
    import numpy as np

    if not path.is_file() or path.stat().st_size != size * 4:
        raise ValueError("Missing or incomplete P75 clip")
    pcm = np.frombuffer(common.checked(path, uid), dtype="<f4")
    if not np.isfinite(pcm).all() or pcm.size != size or pcm.min() == pcm.max():
        raise ValueError("Invalid P75 waveform")
    return pcm.copy()


def clips():
    for uid, size in manifest():
        yield uid, read(DIRECTORY / (uid + ".f32"), uid, size)

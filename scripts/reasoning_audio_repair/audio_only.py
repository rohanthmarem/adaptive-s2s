from __future__ import annotations

import hashlib
import json
import re

from .archive import FIRST, LAST
from .common import CONFIG, SOURCE, check_id, checkpoint, require
from .pcm import HEADER_BYTES, MAX_AUDIO_BYTES, RATES


HEADER = re.compile(rb'\{"body":\{"bounds":"[0-9a-f]{64}","index":"[0-9a-f]{64}","presence":"[0-9a-f]{64}","tasks":\{')
AUDIO = re.compile(rb'([,{])"([0-9a-f]{64})":\{(?:"absent_prior":([2-7]),)?"audio":(\[[a-z0-9_":,{}]{1,4096}\]),"prior":\[')


def check_clip(clip):
    require(type(clip) is dict and set(clip) == {"frames", "pcm_sha256", "rate", "riff_short_bytes", "sha256"},
            "clip_fields")
    check_id(clip["sha256"])
    check_id(clip["pcm_sha256"])
    require(type(clip["frames"]) is int and clip["frames"] > 0
            and clip["frames"] * 2 + HEADER_BYTES <= MAX_AUDIO_BYTES
            and type(clip["rate"]) is int and clip["rate"] in RATES
            and type(clip["riff_short_bytes"]) is int and clip["riff_short_bytes"] in (0, 4), "clip_shape")


def audio_projection(raw, expected):
    suffix = b',"sha256":"' + check_id(expected).encode("ascii") + b'"}\n'
    tail = b'}},"kind":"prepared","protocol":"' + checkpoint(CONFIG).encode("ascii") + b'"' + suffix
    require(raw.endswith(tail), "preparation_footer")
    digest = hashlib.sha256(memoryview(raw)[:-len(suffix)])
    digest.update(b"}")
    require(digest.hexdigest() == expected, "preparation_bytes")
    header = HEADER.match(raw)
    require(header, "preparation_header")
    tasks = {}
    sparse = 0
    previous = ""
    for row in AUDIO.finditer(raw, header.end() - 1, len(raw) - len(tail)):
        delimiter, name, gap, payload = row.groups()
        key = name.decode("ascii")
        require(key > previous and delimiter == (b"," if tasks else b"{"), "task_order")
        clips = json.loads(payload)
        require(FIRST <= len(clips) <= LAST, "turn_range")
        if gap:
            require(int(gap) == len(clips) - 1, "gap_position")
            sparse += 1
        for clip in clips:
            check_clip(clip)
        tasks[key] = {"audio": clips}
        previous = key
    require(len(tasks) == SOURCE["target_rows"] and sparse == 1, "audio_projection")
    return tasks


def read_audio(path, expected):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 128 * 1024**2, "preparation_file")
    return audio_projection(path.read_bytes(), expected)

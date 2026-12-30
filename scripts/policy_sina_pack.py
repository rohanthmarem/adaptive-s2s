import io
import platform
import struct
import tempfile
from pathlib import Path

from scripts import policy_sina_cohort as cohort
from scripts import policy_sina_common as common
from scripts import policy_sina_pcm as pcm
from scripts import policy_sina_source as source


KEY = common.WORK / "cohort.json"


def private_id(kind, value):
    return common.sha(("P75-" + kind + "\0" + value).encode())


def native(raw):
    stream = io.BytesIO(raw)
    fmt, frames = source.wav_header(stream, len(raw))
    codec, rate, channels, bits = fmt
    if (codec, rate, bits) != (1, 44100, 16) or channels not in (1, 2):
        raise ValueError("P75 requires 44.1 kHz PCM16 mono or stereo")
    data = stream.read(2 * channels * frames)
    while stream.tell() < len(raw):
        tail = stream.read(8)
        if len(tail) != 8:
            raise ValueError("Invalid WAVE trailer")
        tag, size = struct.unpack("<4sI", tail)
        if tag in (b"data", b"fmt ") or stream.tell() + size + size % 2 > len(raw):
            raise ValueError("Ambiguous or truncated WAVE payload")
        stream.seek(size + size % 2, io.SEEK_CUR)
    return data, channels, rate


def convert(raw):
    import numpy as np
    import soxr

    data, channels, rate = native(raw)
    samples = np.frombuffer(data, dtype="<i2").reshape(-1, channels)
    mono = samples.mean(axis=1, dtype=np.float64) / 32768.0
    if mono.min() == mono.max():
        raise ValueError("Constant or cancelled native waveform")
    wave = np.ascontiguousarray(soxr.resample(mono, rate, pcm.RATE, quality="HQ"), dtype="<f4")
    if (
        wave.ndim != 1 or not wave.size or 2 * abs(wave.size * rate - mono.size * pcm.RATE) > rate
        or not np.isfinite(wave).all() or wave.max() == wave.min()
    ):
        raise ValueError("Invalid or incomplete resampled waveform")
    return common.sha(data), wave


def stage(archive, rows, spool):
    payloads, _ = source.members(archive, True)
    names = {item.filename for item in payloads}
    if len(rows) != len(names) or {row.member for row in rows} != names:
        raise ValueError("P75 requires a one-to-one archive join")
    items = []
    for row in rows:
        raw = archive.read(row.member)
        native_sha, wave = convert(raw)
        uid = common.sha(wave)
        items.append({
            "uid": uid,
            "samples": int(wave.size),
            "native": native_sha,
            "wav": common.sha(raw),
            "record": private_id("record", row.record),
            "speaker": private_id("speaker", row.speaker),
            "sentence": row.sentence,
            "style": row.style,
            "csif": row.csif,
            "sicv": row.sicv,
        })
        common.store_once(spool / (uid + ".f32"), wave.tobytes())
    duplicates = {
        kind: cohort.collisions(rows, (row[kind] for row in items))
        for kind in ("record", "wav", "native", "uid")
    }
    return sorted(items, key=lambda row: row["uid"]), duplicates


def install(items, spool):
    index = [[row["uid"], row["samples"]] for row in items]
    totals = pcm.totals(index)
    ordered = pcm.validate(index, totals)
    pcm.DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    expected = {uid + ".f32" for uid, _ in ordered}
    if pcm.DIRECTORY.is_symlink() or not {f.name for f in pcm.DIRECTORY.iterdir()} <= expected:
        raise ValueError("Unexpected files in the P75 blind directory")
    for uid, samples in ordered:
        name = uid + ".f32"
        data = common.checked(spool / name, uid)
        if len(data) != 4 * samples:
            raise ValueError("Spool size changed")
        common.store_once(pcm.DIRECTORY / name, data)
    return {
        "totals": totals,
        "manifest_sha256": common.store_once(pcm.INDEX, common.encoded(index)),
        "cohort_sha256": common.store_once(KEY, common.encoded(items)),
    }


def materialize(archive, rows, binding):
    import numpy as np
    import soxr

    with tempfile.TemporaryDirectory(dir=common.WORK) as staging:
        spool = Path(staging)
        items, duplicates = stage(archive, rows, spool)
        receipt = {
            **binding,
            "duplicate_groups": duplicates,
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "soxr": soxr.__version__,
                "libsoxr": getattr(soxr, "__libsoxr_version__", None),
            },
        }
        if any(entry["groups"] for entry in duplicates.values()):
            common.publish("collision.json", {"stage": "duplicate_hold", **receipt})
            raise ValueError("Duplicate P75 records or waveforms prevent capture")
        return common.publish(pcm.LOCK, {
            "stage": "blind_pcm",
            "dtype": "<f4",
            "sample_rate": pcm.RATE,
            **receipt,
            **install(items, spool),
        })

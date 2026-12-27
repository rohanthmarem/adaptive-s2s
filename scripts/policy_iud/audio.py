import argparse
import hashlib
import io
import shutil
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from urllib.error import HTTPError, URLError

from policy_iud import EXP, SOURCE, SPLIT, WORK, read, save, sha, stamp
from policy_iud.catalog import acquire, bound

AUDIO = SOURCE / "wav"
MANIFEST = WORK / "audio.json"
DIGESTS = EXP / "audio.json"


def inspect(raw):
    with wave.open(io.BytesIO(raw)) as stream:
        channels, width, rate, frames, codec, _ = stream.getparams()
        if channels not in (1, 2) or (width, rate, codec) != (2, 48000, "NONE") or not 24000 < frames <= 720000:
            raise ValueError("Unexpected recording format or duration")
        pcm = stream.readframes(frames)
        if len(pcm) != frames * channels * width or not any(pcm):
            raise ValueError("Truncated or silent PCM")
        return {
            "channels": channels, "frames": frames, "pcm": hashlib.sha256(pcm).hexdigest(),
            "wave": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
        }


def metadata(rows, *, online):
    published_bytes = sum(row["size"] for row in rows)
    if published_bytes != 1384891704 or shutil.disk_usage(WORK).free < 6 * 2**30:
        raise ValueError("Check the acquisition and storage budget")

    def obtain(row):
        identifier = row["sha"]
        try:
            content = acquire(row, AUDIO / f"{identifier}.wav", 2_000_000, online)
        except HTTPError as exc:
            return None, f"http_{exc.code}"
        except (TimeoutError, URLError, ConnectionError) as exc:
            return None, type(exc).__name__
        return {"id": identifier} | inspect(content), None

    outcomes = []
    errors = Counter()
    with ThreadPoolExecutor(max_workers=3 if online else 1) as pool:
        for start in range(0, len(rows), 40):
            for item, error in pool.map(obtain, rows[start:start + 40]):
                if item:
                    outcomes.append(item)
                else:
                    errors[error] += 1
            if errors.total() > 8:
                raise RuntimeError(f"Network failures {errors}")
            if online and start % 200 == 0:
                print("verified", len(outcomes), "network failures", errors.total(), flush=True)
    if errors:
        raise RuntimeError(f"Retry remaining downloads {errors}")
    return outcomes


def summarize(records, matrix):
    n = len(records)
    if n != 1540 or any(len({r[field] for r in records}) != n for field in ("id", "pcm", "wave")):
        raise ValueError("Duplicate identity or repeated audio")
    by_id = {r["id"]: r for r in records}
    if {key for rows in matrix.values() for s, i, v, key in rows} != set(by_id):
        raise ValueError("Release inventory changed")
    duration = [r["frames"] / 48000 for r in records]
    return {
        "split": sha(SPLIT), "method": sha(Path(__file__)), "manifest": stamp(records),
        "wave_bytes": sum(r["bytes"] for r in records), "recordings": n, "pcm_duplicates": 0,
        "format": {"channels": dict(Counter(str(r["channels"]) for r in records)), "sample_rate": 48000, "bit_depth": 16},
        "duration_s": {"min": min(duration), "median": median(duration), "max": max(duration), "sum": round(sum(duration), 6)},
        "by_partition": {
            section: {"recordings": len(rows), "digest": stamp([by_id[k] for s, i, v, k in rows])}
            for section, rows in matrix.items()
        },
    }


def recordings():
    records = read(MANIFEST)
    if stamp(records) != read(DIGESTS)["manifest"]:
        raise ValueError("Unexpected waveform manifest")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("fetch", "verify"))
    args = parser.parse_args()
    rows, matrix, _ = bound()
    files = [row for name, row in rows.items() if name.endswith(".wav")]
    files.sort(key=lambda r: stamp(["iud-input", r["sha"]]))
    records = metadata(files, online=args.operation == "fetch")
    result = summarize(records, matrix)
    if args.operation == "fetch":
        save(MANIFEST, records)
        save(DIGESTS, result)
    elif result != read(DIGESTS) or records != recordings():
        raise ValueError("Changed public files")
    print(len(records), sha(DIGESTS), result["duration_s"])


if __name__ == "__main__":
    main()

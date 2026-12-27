import argparse
import hashlib
import json
import struct
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import ZipFile

from reasoning_gap_data import (
    EXPERIMENT,
    ROOT,
    atomic,
    checked,
    digest,
    fingerprint,
    require,
    validate_manifest,
    write_json,
)

PLAN = EXPERIMENT / "gap_external_plan.json"
PIN = "32fff52b9000577df6fe8ebbde640ce885b7e8ca0831825219dd4f1936cf334d"
checked(PLAN, PIN)
SPEC = json.loads(PLAN.read_bytes())
FDB = SPEC["fdb"]
BENCH = SPEC["livekit"]
CONTROL = SPEC["control"]
ROOT_FDB = ROOT / FDB["root"]
CACHE = ROOT / "out/reasoning/gap_external"
INDEX = CACHE / "input.json"
AUDIT = EXPERIMENT / "gap_external_inputs.json"
LOCK = EXPERIMENT / "gap_external_predictions.json"
RESULT = EXPERIMENT / "gap_external_results.json"
MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--pipecat-ai--smart-turn-v3/snapshots"
    / CONTROL["smart_checkpoint"]
)
FIRST_ID, LAST_ID = FDB["numeric_ids_inclusive"]
COUNTS = {
    "fdb": LAST_ID + 1 - FIRST_ID,
    "livekit": sum(BENCH["expected_cohorts"].values()),
}


def committed(path):
    key = "HEAD:" + path.relative_to(ROOT).as_posix()
    payload = subprocess.check_output(
        ["git", "show", key], stdin=subprocess.DEVNULL, cwd=ROOT, timeout=5
    )
    require(path.read_bytes() == payload, f"Uncommitted input {path.name}")
    return json.loads(payload)


def verify():
    committed(PLAN)
    validate_manifest(SPEC["pins"])
    checked(MODEL, CONTROL["smart_sha256"])


def shards(fetch=False):
    for name, (size, checksum) in BENCH["files"].items():
        path = CACHE / "public" / name
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".parquet.part")
            url = f"{BENCH['source']}/resolve/{BENCH['revision']}/data/en/{name}"
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--connect-timeout",
                    "4",
                    "--max-time",
                    "150",
                    "--retry",
                    "1",
                    "--retry-max-time",
                    "160",
                    "--max-filesize",
                    str(size),
                    "--output",
                    str(temp),
                    url,
                ],
                stdin=subprocess.DEVNULL,
                check=True,
                timeout=315,
            )
            checked(temp, checksum)
            temp.replace(path)
        require(path.stat().st_size == size, f"Bad shard length {name}")
        checked(path, checksum)
        yield path


def verify_fdb():
    archive = ROOT_FDB.with_suffix(".zip")
    checked(archive, FDB["archive_sha256"])
    expected = {
        f"{i}/{name}" for i in range(FIRST_ID, LAST_ID + 1) for name in FDB["list"]
    }
    found = {p.relative_to(ROOT_FDB).as_posix() for p in ROOT_FDB.glob("*/*")}
    require(found == expected, "Unexpected extracted FDB content")
    other = sorted(p.name for p in ROOT_FDB.iterdir() if not p.name.isdigit())
    require(other == FDB["directory_extras"], "Unexpected FDB top-level files")
    hashes = {}
    with ZipFile(archive) as z:
        prefix = ROOT_FDB.name + "/"
        members = [
            x.filename[len(prefix) :]
            for x in z.infolist()
            if x.filename.startswith(prefix) and not x.is_dir()
        ]
        require(
            sorted(members) == sorted(expected | set(other)), "FDB archive mismatch"
        )
        for key in sorted(expected):
            with z.open(prefix + key) as source:
                checksum = hashlib.file_digest(source, "sha256").hexdigest()
            checked(ROOT_FDB / key, checksum)
            hashes[key] = checksum
    return {
        "matched_files": len(hashes),
        "payload_sha256": fingerprint(hashes),
        "extras": other,
    }


def rows(columns):
    import pyarrow as arrow
    from pyarrow import parquet

    arrow.set_cpu_count(1)
    arrow.set_io_thread_count(1)
    arrow.set_memory_pool(arrow.system_memory_pool())
    for path in shards():
        reader = parquet.ParquetFile(
            path, memory_map=False, buffer_size=65536, pre_buffer=False
        )
        try:
            for group in range(reader.num_row_groups):
                for batch in reader.iter_batches(
                    batch_size=1, columns=columns, use_threads=False, row_groups=[group]
                ):
                    yield from batch.to_pylist()
                arrow.default_memory_pool().release_unused()
        finally:
            reader.close()


def wave_data(data):
    view = memoryview(data)
    magic, size, fmt = struct.unpack_from("<4sI4s", view)
    require(
        magic == b"RIFF" and fmt == b"WAVE" and size + 8 == len(view), "Invalid RIFF"
    )
    offset = 12
    chunks = {}
    while offset + 8 <= len(view):
        kind, n = struct.unpack_from("<4sI", view, offset)
        offset += 8
        require(offset + n <= len(view), "Truncated WAV")
        if kind in (b"fmt ", b"data"):
            require(kind not in chunks, "Duplicate WAV fields")
            chunks[kind] = view[offset : offset + n]
        offset += n + n % 2
    require(len(chunks) == 2 and offset == len(view), "Incomplete WAV")
    code, channels, rate, speed, width, bits = struct.unpack_from(
        "<HHIIHH", chunks[b"fmt "]
    )
    audio = chunks[b"data"]
    require(
        channels == 1
        and (code, bits, rate) in ((3, 32, 24000), (3, 32, 16000), (1, 16, 16000))
        and width * 8 == bits
        and speed == rate * width
        and len(audio) > 0
        and len(audio) % width == 0,
        f"Unsupported WAV {code=}, {channels=}, {rate=}, {bits=}",
    )
    return rate, len(audio) // width, audio


@dataclass(frozen=True, slots=True)
class Clip:
    source: str
    index: int
    rate: int
    samples: int
    sha256: str

    @property
    def key(self):
        return f"{self.source}-{self.index:04d}"

    @property
    def path(self):
        if self.source == "fdb":
            return ROOT_FDB / str(self.index + FIRST_ID) / "input.wav"
        return CACHE / "waves" / (self.key + ".wav")

    @property
    def us(self):
        return round(self.samples * 1_000_000 / self.rate)

    @property
    def pilot(self):
        return self.index < 4 or self.index == COUNTS[self.source] - 1

    def audio(self):
        rate, samples, payload = wave_data(self.path.read_bytes())
        require(
            (rate, samples, hashlib.sha256(payload).hexdigest())
            == (self.rate, self.samples, self.sha256),
            f"Changed audio {self.key}",
        )
        return payload


def ingest(source, index, blob):
    rate, count, payload = wave_data(blob)
    require(rate == {"fdb": 24000, "livekit": 16000}[source], "Unexpected rate")
    clip = Clip(source, index, rate, count, hashlib.sha256(payload).hexdigest())
    if source == "livekit":
        atomic(clip.path, lambda out: out.write(blob))
    return clip


def validate(clips):
    require(
        [(c.source, c.index) for c in clips]
        == [(source, i) for source, n in COUNTS.items() for i in range(n)],
        "Missing or reordered clips",
    )
    return clips


def prepare():
    verify()
    evidence = verify_fdb()
    clips = [
        ingest("fdb", i, (ROOT_FDB / str(i + FIRST_ID) / "input.wav").read_bytes())
        for i in range(COUNTS["fdb"])
    ]
    for i, row in enumerate(rows(["audio.bytes"])):
        require(
            set(row) == {"audio"} and set(row["audio"]) == {"bytes"},
            "Audio-only projection failed",
        )
        clips.append(ingest("livekit", i, row["audio"]["bytes"]))
    validate(clips)
    write_json(INDEX, [asdict(item) for item in clips])
    report = {
        "plan": PIN,
        "fdb_integrity": evidence,
        "wave_manifest": digest(INDEX),
        "datasets": {},
    }
    for source in COUNTS:
        subset = [c for c in clips if c.source == source]
        lengths = [c.samples for c in subset]
        copies = Counter(c.sha256 for c in subset)
        report["datasets"][source] = {
            "rows": len(lengths),
            "unique_pcm": len(copies),
            "rate_hz": subset[0].rate,
            "seconds": sum(lengths) / subset[0].rate,
            "min_samples": min(lengths),
            "max_samples": max(lengths),
            "pilot_seconds": sum(c.us for c in subset if c.pilot) / 1_000_000,
            "cross_source_pcm_duplicates": len(
                set(copies) & {c.sha256 for c in clips if c.source != source}
            ),
        }
    write_json(AUDIT, report)
    print(json.dumps(report), flush=True)


def inventory():
    record = json.loads(AUDIT.read_bytes())
    require(record["plan"] == PIN, "Different external study")
    checked(INDEX, record["wave_manifest"])
    return validate([Clip(**entry) for entry in json.loads(INDEX.read_bytes())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["verify", "fetch"])
    args = parser.parse_args()
    verify()
    print(json.dumps(verify_fdb()), flush=True)
    if args.stage == "fetch":
        for item in shards(fetch=True):
            print(item.name, item.stat().st_size, flush=True)

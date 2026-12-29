from __future__ import annotations

import hashlib
import io
import os
from collections import Counter
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from scripts.reasoning_audio_repair.common import checkpoint, encoded, pin, require, sha, write_once
from scripts.reasoning_audio_repair.footer import Redirects, parquet_options
from scripts.reasoning_audio_repair.transfer import available, copy_response, require_regular
from scripts.reasoning_disputed import PROTOCOL, SOURCE, WORK, components, row_key


SHARD = WORK / "sealed" / "dialogue_state.parquet"
AUDIO = tuple(f"audio_{i}" for i in range(1, SOURCE["max_audio_columns"] + 1))
AUDIO_FIELDS = tuple(f"{column}.bytes" for column in AUDIO)
RESERVE = 2 * 1024**3
MAX_FLAC = 4 * 1024**2
MAX_STORED = 128 * 1024**2
MAX_SAMPLES = 120 * SOURCE["sample_rate"]


def receive(path, opener, source):
    require(path.resolve() == path and not os.path.lexists(path), "occupied_source")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    size = source["bytes"]
    url = "https://huggingface.co/datasets/{repository}/resolve/{revision}/{path}".format(**source)
    request = Request(url, headers={"Range": f"bytes=0-{size - 1}", "Accept-Encoding": "identity"})
    available(path.parent, RESERVE + size)
    fd = os.open(partial, os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream, opener.open(request, timeout=7) as answer:
        copy_response(answer, stream, 0, size, path.parent, RESERVE)
    require(require_regular(partial) == size and checkpoint(partial) == source["sha256"], "source_digest")
    os.link(partial, path)
    partial.unlink()
    return {"bytes": size, "sha256": source["sha256"], "projected_rows": 0}


def transfer():
    return receive(SHARD, build_opener(ProxyHandler({}), Redirects()), SOURCE)


def describe(data):
    import soundfile as sf

    require(0 < len(data) <= MAX_FLAC and data.startswith(b"fLaC"), "flac_envelope")
    with sf.SoundFile(io.BytesIO(data), "r") as audio:
        require(audio.format == SOURCE["format"] and audio.channels == SOURCE["channels"]
                and audio.samplerate == SOURCE["sample_rate"] and 0 < audio.frames <= MAX_SAMPLES, "flac_format")
        samples = audio.read(frames=audio.frames, dtype="int32")
        require(len(samples) == audio.frames, "truncated_flac")
        return samples.astype("<i4", copy=False).tobytes()


def projected_rows(reader, expected_rows):
    import pyarrow as pa

    require(reader.metadata.num_rows == expected_rows, "row_count")
    total = 0
    for group in range(reader.metadata.num_row_groups):
        chunks = reader.metadata.row_group(group)
        paths = [chunks.column(i).path_in_schema for i in range(chunks.num_columns)]
        require(len(set(paths)) == len(paths) and {p for p in paths if p.startswith("audio_") and p.endswith(".bytes")}
                == set(AUDIO_FIELDS), "audio_schema")
        require(all(not chunks.column(i).file_path for i in range(chunks.num_columns)), "external_column")
        count = 0
        for batch in reader.iter_batches(batch_size=1, row_groups=[group], columns=list(AUDIO_FIELDS),
                                         use_threads=False):
            require(batch.num_rows == 1 and tuple(batch.schema.names) == AUDIO, "audio_projection")
            clips = []
            for name in AUDIO:
                cell = batch[name][0]
                require(pa.types.is_struct(cell.type) and [part.name for part in cell.type] == ["bytes"],
                        "unexpected_audio_field")
                if not cell.is_valid or not cell["bytes"].is_valid:
                    continue
                require(name == AUDIO[len(clips)], "noncontiguous_audio")
                raw = cell["bytes"]
                require(pa.types.is_binary(raw.type) or pa.types.is_large_binary(raw.type), "audio_type")
                buffer = raw.as_buffer()
                require(0 < buffer.size <= MAX_FLAC, "flac_size")
                clips.append(buffer.to_pybytes())
            require(clips, "missing_audio")
            yield row_key(total), clips
            count += 1
            total += 1
        require(count == chunks.num_rows, "short_row_group")
    require(total == expected_rows, "projection_coverage")


def inventory(reader, expected_rows, directory):
    require(directory.resolve() == directory, "audio_redirect")
    files, frames, rows = {}, {}, {}
    total_samples = stored = 0
    for key, clips in projected_rows(reader, expected_rows):
        sequence = []
        for data in clips:
            digest = sha(data)
            if digest not in files:
                signal = describe(data)
                pcm, length = sha(signal), len(signal) // 4
                if pcm not in frames:
                    stored += len(signal)
                    require(stored <= MAX_STORED, "audio_storage")
                    path = directory / (pcm + ".pcm")
                    write_once(path, signal)
                    require(checkpoint(path) == pcm, "audio_write")
                require(frames.setdefault(pcm, length) == length, "pcm_frames")
                files[digest] = pcm
                del signal
            pcm = files[digest]
            total_samples += frames[pcm]
            sequence.append(pcm)
        require(key not in rows, "duplicate_row")
        rows[key] = sequence
    clusters = Counter(components(rows).values())
    private = {"order": rows, "frames": frames, "encoded_to_pcm": files}
    report = {
        "rows": len(rows), "clips": sum(map(len, rows.values())), "unique_pcm": len(frames),
        "unique_flac": len(files), "stored_bytes": stored, "unique_frames": sum(frames.values()),
        "total_frames": total_samples, "max_frames": max(frames.values()), "audio_components": len(clusters),
        "largest_audio_component": max(clusters.values()), "fields": list(AUDIO_FIELDS),
    }
    return private, report


def census(path: Path, directory: Path, source):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    require(path.resolve() == path and require_regular(path) == source["bytes"], "source_size")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        require(hashlib.file_digest(stream, "sha256").hexdigest() == source["sha256"], "source_digest")
        stream.seek(0)
        with pq.ParquetFile(stream, **parquet_options()) as reader:
            private, report = inventory(reader, source["rows"], directory)
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns), "source_changed")
    return private, report


def prepare():
    available(WORK, RESERVE + MAX_STORED + 2**20)
    private, report = census(SHARD, WORK / "signals", SOURCE)
    record = {"protocol": checkpoint(PROTOCOL), "source": SOURCE["sha256"], **private}
    digest = pin(record)
    write_once(WORK / "index.json", encoded({"sha256": digest, **record}) + b"\n")
    return {"index_pin": digest, **report}

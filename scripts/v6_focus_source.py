import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
PROTOCOL = BASE / "experiments/encoder_v6/focus_protocol.json"
SPEC = json.loads(PROTOCOL.read_text())
WORK = BASE / "out/encoder_v6/expresso"
LEXEME = re.compile(r"[a-z]+(?:'[a-z]+)*")


def words(text):
    return LEXEME.findall(text.lower().replace("*", ""))


def stress(text):
    if text.count("*") % 2:
        raise ValueError("Unbalanced stress annotation")
    mask, active = [], False
    for c in text:
        if c == "*":
            active = not active
        else:
            mask.append(active)
    return [int(any(mask[m.start():m.end()])) for m in LEXEME.finditer(text.lower().replace("*", ""))]


def training(records, held_ids):
    held = {r["id"]: tuple(words(r["text"])) for r in records if r["id"] in held_ids}
    if set(held) != held_ids:
        raise ValueError("Missing benchmark recordings")
    prompts = set(held.values())
    return {r["id"] for r in records if r["style"] == "emphasis" and r["id"] not in held
            and tuple(words(r["text"])) not in prompts}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pairs(work):
    path = work / "focus.json"
    if not path.is_file():
        with urllib.request.urlopen(SPEC["benchmark"], timeout=20) as response:
            data = response.read(2**20)
        if hashlib.sha256(data).hexdigest() != SPEC["sha256"]:
            raise ValueError("Wrong pair list")
        path.write_bytes(data)
    if sha(path) != SPEC["sha256"]:
        raise ValueError("Changed benchmark")
    rows = json.loads(path.read_text())
    if len(rows) != SPEC["evaluation"]["pairs"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid benchmark dimensions")
    return rows


def copy_range(source, file, start, end, total):
    headers = {"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}
    with urllib.request.urlopen(urllib.request.Request(source, headers=headers), timeout=28) as stream:
        if stream.status != 206 or stream.headers["Content-Range"] != f"bytes {start}-{end-1}/{total}":
            raise ValueError("Mismatched input range")
        file.seek(start)
        while file.tell() < end:
            data = stream.read(min(512 * 1024, end - file.tell()))
            if not data:
                raise ValueError("Short shard read")
            file.write(data)


def shard(work, k, groups):
    import pyarrow.parquet as pq

    source = f'{SPEC["audio"]}/resolve/{SPEC["revision"]}/read/train-{int(k):05d}-of-00012.parquet'
    path = work / f"speech_{k}.parquet"
    if not path.is_file():
        req = urllib.request.Request(source, headers={"Range": "bytes=-65536"})
        with urllib.request.urlopen(req, timeout=20) as stream:
            if stream.status != 206:
                raise ValueError("Need partial reads")
            total = int(stream.headers["Content-Range"].split("/")[-1])
            footer = stream.read(65537)
            if len(footer) != 65536 or footer[-4:] != b"PAR1" or not 65536 < total < 1024 ** 3:
                raise ValueError("Invalid parquet footer")
        with path.open("wb") as out:
            out.write(b"PAR1")
            out.seek(total - len(footer))
            out.write(footer)
    meta = pq.ParquetFile(path).metadata
    for i in groups:
        marker = work / f"speech_{k}_{i}.ok"
        group = meta.row_group(i)
        first, last = group.column(0), group.column(group.num_columns - 1)
        begin = first.dictionary_page_offset or first.data_page_offset
        end = (last.dictionary_page_offset or last.data_page_offset) + last.total_compressed_size
        if not 4 <= begin < end < path.stat().st_size or end - begin > 120 * 1024**2:
            raise ValueError("Unexpected speech group size")
        if not marker.exists():
            with path.open("r+b") as out:
                copy_range(source, out, begin, end, path.stat().st_size)
            marker.write_text(SPEC["revision"])
            print("fetched", k, i, end - begin, flush=True)
        if marker.read_text() != SPEC["revision"]:
            raise ValueError("Cached row group has a different revision")
    return path


def prepare(work, fetch_only):
    import pyarrow.parquet as pq

    work.mkdir(parents=True, exist_ok=True)
    pairlist = pairs(work)
    held = {Path(row[key]).stem for row in pairlist for key in ("audio_a", "audio_b")}
    if len(held) != SPEC["evaluation"]["files"]:
        raise ValueError("Unexpected pair recordings")
    records = {}
    for k, groups in SPEC["shards"].items():
        path = shard(work, k, groups)
        if fetch_only:
            continue
        folder = work / "clips"
        folder.mkdir(exist_ok=True)
        source = pq.ParquetFile(path)
        for batch in source.iter_batches(batch_size=12, row_groups=groups, use_threads=False):
            for item in batch.to_pylist():
                key = item["id"]
                if item["style"] != "emphasis" and key not in held:
                    continue
                if key in records or not re.fullmatch(r"ex0[1-4]_[a-z_]+_[0-9]{5}", key):
                    raise ValueError("Unexpected clip ID")
                audio = item.pop("audio")["bytes"]
                if not audio.startswith((b"RIFF", b"fLaC")):
                    raise ValueError("Expected speech audio")
                (folder / (key + ".wav")).write_bytes(audio)
                records[key] = item | {"sha": hashlib.sha256(audio).hexdigest()}
    if fetch_only:
        return
    train = training(records.values(), held)
    for row in pairlist:
        for key in ("audio_a", "audio_b"):
            if records[Path(row[key]).stem]["text"] != row["meta_info"][key + "_transcript"]:
                raise ValueError("Source transcripts differ")
    rows = [item | {"split": "probe" if key in train else "benchmark"} for key, item in sorted(records.items())
            if key in held or key in train]
    payload = work / "sources.json"
    payload.write_text(json.dumps(rows, sort_keys=True, separators=(",", ":")))
    if sha(payload) != SPEC["sources"]:
        raise ValueError("Unexpected training split or audio digest")
    print("sources", len(rows), "train", len(train), "benchmark", len(held), sha(payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    prepare(args.work, args.fetch_only)

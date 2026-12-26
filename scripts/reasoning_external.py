import argparse
import io
import json
import re
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from operator import index
from pathlib import Path
from urllib.request import Request, urlopen

from benchmark_reasoning import EXPERIMENT, source_hashes

PROTOCOL = json.loads((EXPERIMENT / "semantic_protocol.json").read_text())["external"]


def digest_bytes(data):
    return sha256(data).hexdigest()


def pinned_json(url, source):
    with urlopen(url, timeout=10) as response:
        data = response.read(2_000_000)
    if digest_bytes(data) != source["sha256"]:
        raise ValueError("The public data changed")
    rows = json.loads(data)
    if len(rows) != source["rows"]:
        raise ValueError("Incomplete public split")
    return rows


class RemoteColumns(io.RawIOBase):
    def __init__(self, url, size):
        super().__init__()
        self.url = url
        self.size = size
        self.position = 0
        self.downloaded = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        pos = (0, self.position, self.size)[whence] + index(offset)
        if not 0 <= pos <= self.size:
            raise ValueError("Invalid file position")
        self.position = pos
        return pos

    def read(self, size=-1):
        if size < 0 or size > 1_000_000 or self.downloaded + size > 2_000_000:
            raise ValueError("Expected metadata and selected text columns only")
        size = min(size, self.size - self.position)
        if not size:
            return b""
        span = f"{self.position}-{self.position + size - 1}"
        request = Request(self.url, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=10) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {span}/{self.size}":
                raise ValueError("The data host did not honor the column range")
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("Incomplete text column")
        self.position += size
        self.downloaded += size
        return data


def spoken_split(split, source):
    from pyarrow.parquet import ParquetFile

    count, *sizes = source["splits"][split]
    received = 0
    records = []
    for shard, size in enumerate(sizes):
        name = f"{split}-{shard:05}-of-{len(sizes):05}.parquet"
        url = f"{source['url']}/resolve/{source['revision']}/data/{name}"
        with RemoteColumns(url, size) as stream:
            table = ParquetFile(stream, pre_buffer=False).read(columns=source["fields"], use_threads=False)
            records.extend((r["context_transcript"], r["answer"]["text"]) for r in table.to_pylist())
            received += stream.downloaded
    if len(records) != count or any(not text or not answers for text, answers in records):
        raise ValueError("Incomplete Spoken-MQA split")
    return records, received


def corpora():
    source = PROTOCOL["svamp"]
    url = f"https://raw.githubusercontent.com/arkilpatel/SVAMP/{source['revision']}/SVAMP.json"
    rows = pinned_json(url, source)
    yield "svamp", [(r["Body"].strip() + " " + r["Question"].strip(), [str(r["Answer"])]) for r in rows], 0
    source = PROTOCOL["tot_arithmetic"]
    url = f"{source['url']}/resolve/{source['revision']}/tot_arithmetic/test.json"
    rows = pinned_json(url, source)
    yield "tot_instruction_screen", [(r["question"], []) for r in rows], 0
    for split in PROTOCOL["spoken_mqa"]["splits"]:
        yield split, *spoken_split(split, PROTOCOL["spoken_mqa"])


def scalar(text):
    token = text.lower().strip().removeprefix("that's ").removeprefix("the gap is ")
    token = token.replace("minus ", "-", 1).rstrip(".")
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?: [a-z]+)?", token)
    return Fraction(match[1]) if match else None


def external_score(records, planner):
    counts = Counter(n=len(records), answered=0, correct=0, clarify=0, fallback=0)
    errors = []
    for i, (text, answers) in enumerate(records):
        plan = planner(text)
        if plan is None:
            counts["fallback"] += 1
        elif plan.action == "clarify":
            counts["clarify"] += 1
        else:
            counts["answered"] += 1
            number = scalar(plan.direct_reply)
            if number is not None and any(number == scalar(x) for x in answers):
                counts["correct"] += 1
            else:
                errors.append(i)
    return {**counts, "wrong_or_unscored": errors}


def main():
    parser = argparse.ArgumentParser(description="Fetch pinned public text fields for held-out evaluation.")
    parser.add_argument("--fetch", required=True, action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.metadata_only:
        from reasoning_semantic_benchmark import planners
    splits = {}
    for name, records, transferred in corpora():
        packed = json.dumps(records, separators=(",", ":")).encode()
        splits[name] = {
            "sha256": digest_bytes(packed),
            "rows": len(records),
            "length_at_most_512": sum(len(text) <= 512 for text, _ in records),
            "parquet_bytes": transferred,
        }
        if not args.metadata_only:
            splits[name]["arms"] = {arm: external_score(records, f) for arm, f in planners().items()}
    report = json.dumps({"source": source_hashes(), "splits": splits}, sort_keys=True, indent=2)
    if args.output:
        args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

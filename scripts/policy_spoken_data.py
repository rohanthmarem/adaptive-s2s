import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/policy/spoken"
DATA = BASE / "data"
RUNS = BASE / "runs"
PROTOCOL = BASE / "protocol.json"
PANEL = BASE / "panel.json"
REGIONS = ("usa", "kenya", "ind_s")
SPLITS = ("dev", "test")


def read(path):
    return json.loads(path.read_text())


def write_new(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def acquire(folder, files, download=False):
    if download:
        folder.mkdir(exist_ok=True, parents=True)
    for name, info in files.items():
        path = folder / name
        if not path.exists() and download:
            temp = path.with_suffix(".part")
            subprocess.run(
                [
                    "curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                    "--connect-timeout", "5", "--max-time", "90", "--max-filesize",
                    str(info["bytes"]), "-o", str(temp), info["url"],
                ],
                stdin=subprocess.DEVNULL, check=True,
            )
            if file_hash(temp) != info["sha256"]:
                raise ValueError(f"Bad download for {name}")
            temp.replace(path)
        if path.stat().st_size != info["bytes"] or file_hash(path) != info["sha256"]:
            raise ValueError(f"Changed source file {name}")


def parquet(region):
    import pyarrow.parquet as pq

    return pq.ParquetFile(DATA / f"{region}-00000-of-00001.parquet", buffer_size=65536)


def metadata():
    rows = None
    for region in REGIONS:
        with parquet(region) as table:
            current = table.read(columns=["prompt", "reference"], use_threads=False).to_pylist()
        if len(current) != 553 or len({item["prompt"] for item in current}) != len(current):
            raise ValueError("Expected 553 distinct SD-QA questions")
        if rows is not None and current != rows:
            raise ValueError("Unpaired regional questions or references")
        rows = current
    return rows


def source_index(folder):
    index = {}
    speakers = defaultdict(list)
    readers = defaultdict(set)
    for split in SPLITS:
        with (folder / f"{split}-english.csv").open() as handle:
            for row in csv.DictReader(handle):
                q = row["english-gold"]
                if q in index:
                    raise ValueError("Ambiguous official question")
                index[q] = split, row["ID"]
        for region in REGIONS:
            with (folder / f"{split}-{region}.csv").open() as handle:
                for row in csv.DictReader(handle):
                    reader = region, row["user_id"]
                    readers[split].add(reader)
                    speakers[split, row["example_id"], region].append(reader)
    anon = {key: i for i, key in enumerate(sorted(set.union(*readers.values())))}
    return index, speakers, readers["test"], anon


def category(question, reference):
    if len(question.split()) > 18 or question.count("?") != 1 or not question.endswith("?"):
        return None
    if not 1 <= len(reference.split()) <= 4:
        return None
    first = question.lower().split()[0]
    if first == "who" and not re.match(r"who (?:is|owns|runs|old) ", question, re.I):
        return "who"
    if first == "when" and re.fullmatch("[12][0-9]{3}", reference):
        return "year"
    if re.match(r"how (?:many|old was) ", question, re.I) and len(reference.split()) == 1:
        return "count"
    if first in ("what", "what's", "which", "where") and re.fullmatch(
        r"[A-Za-z][ A-Za-z-]*", reference
    ) and len(reference.split()) <= 2:
        return "entity"
    return None


def select(rows, index, rules):
    questions, speakers, test_readers, anon = index
    pools = defaultdict(list)
    for i, row in enumerate(rows):
        q, answer = row["prompt"], row["reference"]
        kind = category(q, answer)
        if not kind:
            continue
        split, qid = questions[q]
        keys = [speakers[split, qid, region] for region in REGIONS]
        if any(len(k) != 1 or not k[0][1] for k in keys):
            continue
        if split == "dev" and any(k[0] in test_readers for k in keys):
            continue
        pools[split, kind].append({
            "row": i, "source_id": qid, "split": split, "group": kind,
            "question": digest(rules["salt"] + q),
            "speakers": {r: anon[k[0]] for r, k in zip(REGIONS, keys, strict=True)},
        })
    used = set()
    chosen = []
    sizes = {}
    for split in SPLITS:
        for group, n in rules["quota"][split].items():
            candidates = sorted(pools[split, group], key=lambda r: r["question"])
            sizes[f"{split}/{group}"] = len(candidates)
            count = 0
            for item in candidates:
                key = str(item["row"])
                if key in rules["exclude"]:
                    used.add(key)
                    continue
                chosen.append(item)
                count += 1
                if count == n:
                    break
            if count != n:
                raise ValueError(f"Insufficient eligible rows in {split}/{group}")
    if used != set(rules["exclude"]):
        raise ValueError(f"Unexpected exclusions {sorted(set(rules['exclude']) - used)}")
    if not set(rules["aliases"]).issubset({str(r["row"]) for r in chosen}):
        raise ValueError("Aliases outside selected panel")
    return {"eligible": sizes, "questions": chosen}


def locked_panel(config, freeze=False):
    rows = metadata()
    current = select(rows, source_index(DATA), config["selection"])
    if freeze:
        write_new(PANEL, current)
    if current != read(PANEL):
        raise ValueError("Panel has changed")
    return current["questions"], rows


def recordings(panel):
    wanted = {r["row"] for r in panel}
    for region in REGIONS:
        offset = 0
        with parquet(region) as table:
            for batch in table.iter_batches(batch_size=1, columns=["audio.bytes"], use_threads=False):
                for i, audio in enumerate(batch.column(0), start=offset):
                    if i in wanted:
                        yield f"{i}/{region}", audio["bytes"].as_py()
                offset += len(batch)
        if offset != 553:
            raise ValueError(f"Truncated {region}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    config = read(PROTOCOL)
    acquire(DATA, config["files"], args.download)
    panel, _ = locked_panel(config, args.freeze)
    print("source bytes", sum(f["bytes"] for f in config["files"].values()))
    for split in SPLITS:
        rows = [r for r in panel if r["split"] == split]
        counts = Counter(r["group"] for r in rows)
        print(split, len(rows), dict(counts), "reader IDs", {
            region: len({r["speakers"][region] for r in rows}) for region in REGIONS
        })
    print("panel", file_hash(PANEL))


if __name__ == "__main__":
    main()

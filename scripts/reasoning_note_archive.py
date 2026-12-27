import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/reasoning/note"
RECORD = ROOT / "experiments/reasoning"
REVISION = "d8459311a6578cd438a785bf19dd2fa757ade1c5"
ARCHIVE = OUT / "meetings.zip"
URL = f"https://codeload.github.com/hkim-etri/ExplainMeetSum/zip/{REVISION}"
TREE = "https://api.github.com/repos/hkim-etri/ExplainMeetSum/git/trees/"
SOURCE = f"ExplainMeetSum-{REVISION}/data/ExplainMeetSum/"
SPLITS = {"train": 161, "val": 35, "test": 35}


def require(value, label):
    if not value:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as buffer:
        return hashlib.file_digest(buffer, "sha256").hexdigest()


def encode(data):
    return (
        json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
        + b"\n"
    )


def write(path, data):
    if path.exists():
        require(path.read_bytes() == data, "Existing output differs")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.replace(path)


def entries(archive, split):
    require(split in SPLITS, "Unknown split")
    folder = SOURCE + split + "/"
    names = sorted(
        n for n in archive.namelist() if n.startswith(folder) and n.endswith(".json")
    )
    require(len(names) == len(set(names)) == SPLITS[split], "Unexpected split size")
    return names


def fetch(url, path, cap):
    if path.exists():
        require(path.stat().st_size < cap, "Cached file too large")
        return
    started = time.monotonic()
    tmp = path.with_suffix(".partial")
    with urllib.request.urlopen(url, timeout=9) as f, tmp.open("wb") as dest:
        while block := f.read(65536):
            require(
                time.monotonic() - started < 28 and dest.tell() + len(block) < cap,
                "Transfer limit",
            )
            dest.write(block)
    tmp.replace(path)


def acquire():
    OUT.mkdir(parents=True, exist_ok=True)
    fetch(TREE + REVISION + "?recursive=1", OUT / "tree.json", 600_000)
    tree = json.loads((OUT / "tree.json").read_bytes())
    require(tree["sha"] == REVISION and not tree["truncated"], "Tree revision")
    fetch(URL, ARCHIVE, 34_000_000)
    inventory = {item["path"]: item for item in tree["tree"]}
    with zipfile.ZipFile(ARCHIVE) as archive:
        require(archive.comment.decode() == REVISION, "Archive revision")
        for split in SPLITS:
            for name in entries(archive, split):
                require(
                    archive.getinfo(name).file_size
                    == inventory[name.split("/", 1)[1]]["size"],
                    "File size",
                )
    print(ARCHIVE.stat().st_size, sha(ARCHIVE))


if __name__ == "__main__":
    acquire()

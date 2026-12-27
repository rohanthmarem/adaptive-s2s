import csv
import json
import math
import re
import sqlite3
import tarfile
from functools import cache

import numpy as np

from scripts.v6_cache import digest
from scripts.v6_nv_index import ANNOTATIONS, BASE, CFG, DATABASE, SOURCE, WORK, assign
from scripts.v6_nv_index import DESIGN as POLICY

DESIGN = POLICY.with_name("nv_extended.json")
CONFIG = json.loads(DESIGN.read_bytes())
OUTPUT = WORK / "extended"
COLUMNS = [
    ("show", "<u4"),
    ("part", "<u4"),
    ("phase", "u1"),
    ("seconds", "<f8"),
    ("targets", "<f4", 3),
]
PHASES = ("train", "dev", "hold")
RECORD = re.compile(r"MSP-PODCAST_(\d+)")


def table(rows, licenses, old, score=False):
    @cache
    def identity(name):
        if name in old or licenses.get(name) not in CONFIG["license"]:
            return None
        match = RECORD.fullmatch(name)
        if match is None:
            raise ValueError("Invalid recording name")
        split = PHASES.index(assign(name))
        return int(match[1]), split

    def records():
        for row in rows:
            key = identity(row["Document"])
            if key is None:
                continue
            show, phase = key
            if score and phase != 2:
                continue
            part = int(row["Part Number"])
            seconds = float(row["total time"])
            if (
                part < 0
                or part >= 2**32
                or not 1 <= seconds <= 24
                or row["NUM_SPKS"] != "1"
            ):
                raise ValueError("Invalid speech annotation")
            target = (0.0, 0.0, 0.0)
            if phase != 2 or score:
                target = tuple(float(row[k]) for k in CONFIG["labels"])
                if not all(map(math.isfinite, target)):
                    raise ValueError("Non-finite affect annotation")
            yield show, part, phase, seconds, target

    data = np.fromiter(records(), dtype=COLUMNS)
    if not np.isfinite(data["targets"]).all():
        raise ValueError("Affect target overflow")
    order = np.lexsort((data["part"], data["show"]))
    data = data[order]
    same = data["show"][:-1] == data["show"][1:]
    if np.any(same & (data["part"][:-1] == data["part"][1:])):
        raise ValueError("Duplicate podcast identifier")
    if np.any(same & (data["phase"][:-1] != data["phase"][1:])):
        raise ValueError("Recording alias crosses partitions")
    return data


def previous_shows():
    if (
        digest(POLICY) != CONFIG["policy"]
        or digest(WORK / "index.json") != CONFIG["prior"]
        or CFG["license"] != CONFIG["license"]
        or CFG["targets"] != CONFIG["labels"]
        or digest(SOURCE / "audio_license.csv") != BASE["license_sha"]
        or digest(ANNOTATIONS) != CONFIG["table"]
    ):
        raise ValueError("Changed corpus source or split")
    db = sqlite3.connect(DATABASE.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        shows = {r[0] for r in db.execute("select distinct recording from clips")}
    finally:
        db.close()
    if len(shows) != 686:
        raise ValueError("Missing source recordings")
    return shows


def collect(score=False):
    old = previous_shows()
    with (SOURCE / "audio_license.csv").open(newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        next(reader)
        licenses = dict(reader)
    if any(name != f"MSP-PODCAST_{int(name.split('_')[-1]):04d}" for name in old):
        raise ValueError("Ambiguous prior show name")
    with tarfile.open(ANNOTATIONS, "r|gz") as archive:
        member = archive.next()
        if not member.name.endswith("/Scaling_100%.csv"):
            raise ValueError("Missing full release")
        with archive.extractfile(member) as stream:
            data = table(
                csv.DictReader(line.decode("utf-8-sig") for line in stream),
                licenses,
                old,
                score,
            )
    if set(data["show"]) & {int(s.split("_")[-1]) for s in old}:
        raise ValueError("Prior recording in expansion")
    for k, expected in CONFIG["new"].items():
        if score and k != "hold":
            continue
        mask = data["phase"] == PHASES.index(k)
        if [int(mask.sum()), len(np.unique(data["show"][mask]))] != expected:
            raise ValueError(f"Unexpected membership for {k}")
    return data


def prepare():
    data = collect()
    if data["targets"][data["phase"] == 2].any():
        raise ValueError("Unexpected outcome access")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "expanded.npy"
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.save(f, data, allow_pickle=False)
    if digest(temp) != CONFIG["blind_index"] or (
        path.exists() and digest(path) != digest(temp)
    ):
        raise ValueError("Expanded training membership changed")
    temp.replace(path)
    print(path.name, len(data), digest(path))
    for i, phase in enumerate(PHASES):
        select = data["phase"] == i
        print(
            phase,
            int(select.sum()),
            len(np.unique(data["show"][select])),
            round(data["seconds"][select].sum().item() / 3600, 3),
        )
    return path


if __name__ == "__main__":
    prepare()

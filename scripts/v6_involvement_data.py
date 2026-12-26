import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from prepare_conversation import fetch
from prepare_icsi import ARCHIVE, DIRECTORY, MIRROR, REVISION, annotations
from train_v6 import digest

PROTOCOL = Path("experiments/encoder_v6/icsi_involvement_protocol.json")
BASE = Path("out/encoder_v6/icsi")


def parameters():
    settings = json.loads(PROTOCOL.read_text())
    if REVISION != settings["revision"] or digest(DIRECTORY / ARCHIVE) != settings["archive_sha"]:
        raise ValueError("Changed ICSI source")
    return settings


def recording(name):
    path = DIRECTORY / "audio" / f"{name}.interaction.wav"
    return path if path.exists() else BASE / "audio" / path.name


def download(item):
    name, expected = item
    path = recording(name)
    fetch(f"{MIRROR}/{name}/{path.name}", path, expected)
    meta = sf.info(path)
    if meta.channels != 1 or meta.samplerate != 16000:
        raise ValueError(f"Unexpected ICSI recording at {path}")
    print(name, round(meta.duration), flush=True)


def turns(archive, name):
    entries = []
    for key in archive.namelist():
        if key.startswith(f"ICSIplus/Contributions/WredeHotspots/{name}.") and key.endswith(".involvement.xml"):
            for item in ElementTree.fromstring(archive.read(key)):
                entries.append((item.get("participant"), item.get("type"),
                                float(item.get("starttime")), float(item.get("endtime"))))
    return sorted(entries)


def participation(events, person, start, end):
    lengths = np.maximum(0, np.minimum(end, events["end"]) - np.maximum(start, events["start"]))
    target = lengths[events["speaker"] == person].sum()
    return float(target / max(1e-9, lengths.sum()))


def index(settings):
    criterion = settings["primary"]
    low, high = criterion["bounds_seconds"]
    rows = []
    with ZipFile(DIRECTORY / ARCHIVE) as archive:
        for name in settings["audio_sha256"]:
            events = annotations(archive, name)[0]
            timing = {"start": np.array([e[0] for e in events]), "end": np.array([e[1] for e in events]),
                      "speaker": np.array([e[3] for e in events])}
            for person, tag, start, end in turns(archive, name):
                if tag not in [criterion["positive"], *criterion["negative"]]:
                    raise ValueError(f"Unknown annotation: {tag}")
                supported = low <= round(end - start, 6) <= high
                share = participation(timing, person, start, end)
                rows.append(dict(meeting=name, speaker=person, tag=tag, start=start, end=end,
                                 duration=supported, share=share,
                                 primary=supported and share >= criterion["minimum_target_share_of_timed_speech"]))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    settings = parameters()
    if args.fetch:
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(download, settings["audio_sha256"].items()))
    records = index(settings)
    with gzip.open(BASE / "intervals.json.gz", "wt") as output:
        json.dump({"protocol": digest(PROTOCOL), "rows": records}, output, allow_nan=False)
    for split in ("duration", "primary"):
        subset = [r for r in records if r[split]]
        print(split, len(subset), "of", len(records), "recordings", len({r["meeting"] for r in subset}),
              "participants", len({r["speaker"] for r in subset}))

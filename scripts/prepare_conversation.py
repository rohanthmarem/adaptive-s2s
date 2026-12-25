import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from adaptive_s2s.conversation_model import TICK, WINDOW
from adaptive_s2s.delivery_model import RATE, SAMPLES, acoustic_frames, blocks

BASE = Path("data/conversation")
ANNOTATIONS = "ami_public_manual_1.6.2.zip"
SOURCE = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/"
DIGEST = "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d"
MIRROR = "ggfox00000/dia-AMICorpus-all"
REVISION = "a249db53de253a3a0a864c93a51d613159dfec7c"
WORD_END_FIXES = {"EN2006a.C.words2558": 2162.39}


def fetch(url, path, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    source = path if path.exists() else path.with_suffix(".part")
    if source != path:
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "600", url, "-o", str(source)], check=True
        )
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {path}")
    if source != path:
        source.replace(path)


def meeting_split(name):
    if name.startswith(("EN2003", "EN2006", "IN1005")):
        return "test"
    return "validation" if name.startswith("EN2001") else "train"


def meetings(archive):
    root = ElementTree.fromstring(archive.read("corpusResources/meetings.xml"))
    splits = {}
    for meeting in root:
        name = meeting.attrib["observation"]
        if meeting.get("type") != "nonscenario" or not name.startswith(("EN", "IN")):
            continue
        split = meeting_split(name)
        speakers = {}
        for speaker in meeting:
            code = speaker.attrib["global_name"]
            if not code or splits.setdefault(code, split) != split:
                raise ValueError(f"Missing or overlapping participant in {name}")
            speakers[speaker.attrib["nxt_agent"]] = code
        yield {"meeting": name, "split": split, "speakers": speakers}


def annotations(archive, meeting):
    events = []
    for channel, speaker in meeting["speakers"].items():
        root = ElementTree.fromstring(archive.read(f"words/{meeting['meeting']}.{channel}.words.xml"))
        for item in root:
            if item.tag == "vocalsound" and item.get("type") == "laugh":
                kind = "laugh"
            elif item.tag == "w" and item.get("punc") != "true":
                kind = "filler" if (item.text or "").lower() in {"uh", "um"} else "word"
            else:
                continue
            start, end = float(item.attrib["starttime"]), float(item.attrib["endtime"])
            end = WORD_END_FIXES.get(item.get("{http://nite.sourceforge.net/}id"), end)
            if end < start or start < 0:
                raise ValueError(f"Bad word timing in {meeting['meeting']}")
            events.append((start, end, kind, speaker, item.text or ""))
    return sorted(events)


def labels(events, size):
    target = np.zeros((size, 2), dtype=np.int8)
    uncertain = np.zeros(size, dtype=bool)
    for start, end, kind, _, _ in events:
        if kind == "word":
            continue
        left, right = round(start / TICK), round(end / TICK)
        if start == end:
            if kind == "laugh":
                uncertain[max(0, left - 5) : left + 6] = True
            continue
        target[left : max(left + 1, right), int(kind == "filler")] = 1
    target[uncertain & (target[:, 0] == 0), 0] = -1
    return target


def prepare_one(task):
    directory, entry = task
    name = entry["meeting"]
    file = directory / "audio" / f"{name}.Mix-Headset.wav"
    with ZipFile(directory / ANNOTATIONS) as archive:
        events = annotations(archive, entry)
    with sf.SoundFile(file) as stream:
        if (
            stream.samplerate != RATE
            or stream.channels != 1
            or max(e[1] for e in events) > len(stream) / RATE
        ):
            raise ValueError(f"Unexpected audio for {name}")
        n = len(stream)
        features = np.concatenate(
            [
                blocks(acoustic_frames(audio)[0])
                for audio in stream.blocks(WINDOW * SAMPLES, dtype="float32")
            ]
        )
    if len(features) != (n + SAMPLES - 1) // SAMPLES:
        raise ValueError(f"Missing frames for {name}")
    target = labels(events, len(features))
    np.savez(directory / f"{name}.npz", x=features, labels=target)
    with (directory / f"{name}.jsonl").open("w") as f:
        for event in events:
            print(json.dumps(event), file=f)
    entry.update(
        samples=n,
        ticks=len(features),
        events=(target == 1).sum(0).tolist(),
        uncertain=int((target[:, 0] < 0).sum()),
        audio_sha256=entry["digest"],
    )
    del entry["digest"]
    print(name, entry["split"], entry["ticks"], entry["events"], flush=True)
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    fetch(SOURCE + ANNOTATIONS, args.out / ANNOTATIONS, DIGEST)
    with ZipFile(args.out / ANNOTATIONS) as archive:
        manifest = list(meetings(archive))
    if len(manifest) != 26:
        raise ValueError("Expected 26 AMI research and student meetings")
    digests = json.loads(Path(__file__).with_name("ami_headsets.json").read_text())
    for entry in manifest:
        name = entry["meeting"]
        filename = f"{name}.Mix-Headset.wav"
        url = (
            f"https://huggingface.co/datasets/{MIRROR}/resolve/{REVISION}/amicorpus/{name}/audio/{filename}"
        )
        entry["digest"] = digests[name]
        fetch(url, args.out / "audio" / filename, entry["digest"])
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(prepare_one, [(args.out, entry) for entry in manifest]))
    (args.out / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

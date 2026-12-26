import argparse
import gzip
import hashlib
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

PROTOCOL = Path("experiments/encoder_v6/icsi_headsets_protocol.json")
SETTINGS = json.loads(PROTOCOL.read_text())
BASE = Path("out/encoder_v6/icsi")
TARGET = BASE / "headsets"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(path, url):
    if path.is_file():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "8", "--max-time", "180", url, "-o", tmp],
                   check=True, stdin=subprocess.DEVNULL, timeout=560)
    tmp.replace(path)


def assignments(archive, meeting):
    preamble = archive.read(f"transcripts/{meeting}.mrt").split(b"<Transcript ", 1)[0] + b"</Meeting>"
    root = ElementTree.fromstring(preamble)
    microphones = {m.attrib["Name"]: m.attrib["AudioFile"] for m in root.iter("Channel")}
    return {p.attrib["Name"]: microphones[p.attrib["Channel"]] for p in root.iter("Participant") if "Channel" in p.attrib}


def plan(rows, archive_path):
    if digest(archive_path) != SETTINGS["transcript_sha256"]:
        raise ValueError("Unexpected version of the microphone assignments")
    jobs = defaultdict(list)
    with ZipFile(archive_path) as archive:
        for meeting in sorted({r["meeting"] for r in rows}):
            if not re.fullmatch(r"[A-Za-z]{3}\d{3}", meeting):
                raise ValueError("Invalid meeting")
            participants = assignments(archive, meeting)
            for i, r in enumerate(rows):
                if r["meeting"] != meeting or not r["duration"]:
                    continue
                channel = participants[r["speaker"]]
                if not re.fullmatch(r"chan[0-9A-F]\.sph", channel):
                    raise ValueError("Unexpected microphone name")
                a, b = (round(r[k] * SETTINGS["sample_rate"]) for k in ("start", "end"))
                jobs[f"{meeting}/{channel}"].append((i, a, b))
    return jobs


def decode(path, cuts, output):
    with path.open("rb") as source:
        header = source.read(1024).split(b"end_head")[0]
    values = {name: int(n) for name, n in re.findall(r"^(\w+) -i ([-\d]+)", header.decode("ascii"), re.M)}
    if values["channel_count"] != 1 or values["sample_rate"] != SETTINGS["sample_rate"] or values["sample_n_bytes"] != 2:
        raise ValueError(f"Unexpected microphone format for {path}")
    with tempfile.TemporaryFile(dir=TARGET) as pcm:
        subprocess.run(["nice", "-n", "16", "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
                        "-i", path, "-map", "0:a:0", "-threads", "1", "-f", "s16le", "-"],
                       stdin=subprocess.DEVNULL, stdout=pcm, check=True, timeout=120)
        if pcm.tell() != 2 * values["sample_count"]:
            raise ValueError(f"Incomplete decoding of {path}")
        pcm.seek(0)
        checksum = sum(int(np.frombuffer(chunk, "<i2").sum()) for chunk in iter(lambda: pcm.read(1048576), b""))
        if checksum % 65536 != values["sample_checksum"] % 65536:
            raise ValueError(f"SPHERE checksum mismatch for {path}")
        segments = {}
        for index, a, b in cuts:
            if not 0 <= a < b <= values["sample_count"]:
                raise ValueError(f"Invalid interval for {path}")
            pcm.seek(a * 2)
            segments[str(index)] = np.frombuffer(pcm.read((b - a) * 2), "<i2")
    tmp = output.with_suffix(".partial.npz")
    np.savez(tmp, **segments)
    tmp.replace(output)


def prepare(relative, cuts):
    path = BASE / "channels" / relative
    download(path, SETTINGS["audio"] + "/" + relative)
    key = hashlib.sha256(json.dumps([digest(path), cuts], separators=(",", ":")).encode()).hexdigest()
    output = TARGET / f"{key}.npz"
    if not output.exists():
        decode(path, cuts, output)
    return dict(sha256=digest(path), segments=output.name, fingerprint=digest(output), count=len(cuts))


def samples(rows, manifest):
    if manifest["protocol"] != digest(PROTOCOL) or manifest["labels"] != digest(Path(SETTINGS["reference"])):
        raise ValueError("Microphone protocol changed")
    jobs = plan(rows, BASE / "original.zip")
    if jobs.keys() != manifest["files"].keys():
        raise ValueError("Incomplete headset coverage")
    for relative, cuts in jobs.items():
        record = manifest["files"][relative]
        path = TARGET / record["segments"]
        if digest(path) != record["fingerprint"]:
            raise ValueError("Invalid cached audio")
        with np.load(path) as data:
            for i, a, b in cuts:
                pcm = data[str(i)]
                if pcm.shape != (b - a,) or pcm.dtype != np.dtype("<i2"):
                    raise ValueError("Incorrect segment")
                yield rows[i], pcm.astype(np.float32) / 32768


def run():
    archive = BASE / "original.zip"
    download(archive, SETTINGS["transcripts"])
    TARGET.mkdir(exist_ok=True, parents=True)
    with gzip.open(BASE / "intervals.json.gz", "rt") as f:
        index = json.load(f)
    if digest(Path(SETTINGS["reference"])) != index["protocol"]:
        raise ValueError("Unexpected protocol for involvement data")
    jobs = plan(index["rows"], archive)
    files, errors = {}, []
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(prepare, name, cuts): name for name, cuts in jobs.items()}
        for i, work in enumerate(as_completed(pending), 1):
            name = pending[work]
            try:
                files[name] = work.result()
                print(i, len(jobs), name, files[name]["count"], flush=True)
            except Exception as exc:
                errors.append(name)
                print(name, str(exc), flush=True)
    if errors:
        raise ValueError(f"Missing {len(errors)} files: {errors}")
    manifest = dict(protocol=digest(PROTOCOL), labels=index["protocol"], files=files)
    count = sum(1 for _ in samples(index["rows"], manifest))
    if count != sum(r["duration"] for r in index["rows"]):
        raise ValueError("Incomplete microphone comparison")
    (TARGET / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(count, "verified participant microphone segments")


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    run()

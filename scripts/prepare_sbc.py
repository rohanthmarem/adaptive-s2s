import argparse
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import soxr
import torch
from prepare_conversation import fetch

from adaptive_s2s.conversation_model import TICK, WINDOW
from adaptive_s2s.conversation_speech import CHANNELS, speech_encoder, speech_features
from adaptive_s2s.delivery_model import RATE

DIRECTORY = Path("data/conversation/sbc")
AUDIO = "https://openslr.elda.org/resources/155/SBCSAE.tar.gz"
TRANSCRIPTS = "https://www.linguistics.ucsb.edu/sites/default/files/sitefiles/research/SBC/SBCorpus.zip"
AUDIO_SHA = "d587d08bcfdb6789fde201116c857ad5b6f2b423301d1144be2689655b9a2040"
ANNOTATION_SHA = "1c8eab15fa3bbf8a704086c5868ae22b465fdcb09d0ac5425c98f46a1d4f60ab"
ELIGIBLE = {
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    9,
    10,
    11,
    13,
    15,
    17,
    19,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    42,
    43,
    44,
    45,
    47,
    48,
    49,
    50,
    51,
    52,
    56,
    58,
    59,
    60,
}


def split(n):
    if n >= 47 or n == 44:
        return "test"
    if n in {7, 17, 19, 32, 35}:
        return "validation"
    return "train"


def index(docs):
    participants = defaultdict(list)
    types = {}
    for part in range(1, 5):
        prefix = f"docs/Part_{part}"
        if part == 3:
            ordered = iter(
                [
                    r.split(",")[:2]
                    for r in docs[f"{prefix}/speaker.tbl"].splitlines()
                    if re.match(r"^\d{4},", r)
                ]
            )
        for line in docs[f"{prefix}/segment.tbl"].splitlines():
            m = re.match(r"\s*sbc(\d+)\s+(\w+):\s*(.*)$", line, re.IGNORECASE)
            if not m:
                continue
            n = int(m[1])
            if m[2] == "event_type":
                types[n] = m[3].lower().replace("-", " ")
            if m[2] == "speaker":
                person = m[3].strip()
                if part == 3:
                    code, name = next(ordered)
                    if name.lower() != person.lower():
                        raise ValueError(f"Speaker map mismatch in SBC{n:03}")
                else:
                    code = person.split()[0]
                participants[n].append(code)
    rows = {}
    assigned = {}
    for n, genre in types.items():
        if "face to face" not in genre and "phone conversation" not in genre:
            continue
        name = f"SBC{n:03}"
        people = participants[n]
        if len(people) < 2 or any(
            not p.isdigit() or assigned.setdefault(p, split(n)) != split(n) for p in people
        ):
            raise ValueError(f"Bad or shared participant in {name}")
        rows[name] = {"meeting": name, "speakers": people, "split": split(n)}
    if set(rows) != {f"SBC{n:03}" for n in ELIGIBLE}:
        raise ValueError(
            f"Expected {len(ELIGIBLE)} face-to-face or phone conversations, received {len(rows)}"
        )
    return rows


def markers(content):
    raw = re.sub(r"\(\(.*?\)\)", "", content)
    no_tags = re.sub(r"<[^\s]+\s+|\s+[^\s]+>|\([^)]*\)", " ", raw)
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", re.sub("[=@%~]", "", no_tags.lower()))
    filler = any(w in ("um", "uh") for w in words)
    clean = " ".join(w for w in words if w not in {"um", "uh", "x", "xx", "xxx"})
    return clean, [int(x) for x in ("@" in raw, filler, "(H)" in raw, "=" in raw, "--" in raw, "?" in raw)]


def units(text):
    speaker = ""
    members = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        m = re.match(r"^\s*([\d.]+)\s+([\d.]+)\s+(.*)", line)
        if not m:
            raise ValueError("Missing intonation unit times")
        start, end = float(m[1]), float(m[2])
        rest = m[3].strip()
        if named := re.match(r"^([^\s:]+):\s*(.*)$", rest):
            speaker = named[1].upper()
            rest = named[2]
        if not 0.24 <= end - start <= WINDOW * TICK or "[" in rest or "]" in rest:
            continue
        clean, labels = markers(rest)
        if not clean and not any(labels):
            continue
        participant = (
            members.setdefault(speaker, len(members))
            if speaker and "X" not in speaker and "?" not in speaker
            else None
        )
        yield {"start": start, "end": end, "speaker": participant, "text": clean, "labels": labels}


def extract(archive, annotations):
    docs = {}
    rows = None
    for member in archive:
        if not member.isfile():
            continue
        if re.fullmatch(r"docs/Part_\d/(?:speaker|segment)\.tbl", member.name):
            docs[member.name] = archive.extractfile(member).read().decode("latin1")
            continue
        match = re.fullmatch(r"WAV/(SBC\d{3})\.wav", member.name, re.IGNORECASE)
        if not match:
            continue
        if rows is None:
            rows = index(docs)
        name = match[1].upper()
        if name not in rows:
            continue
        records = list(units(annotations.read(f"TRN/{name}.trn").decode("latin1")))
        audio, sr = sf.read(io.BytesIO(archive.extractfile(member).read()), dtype="float32", always_2d=True)
        if sr != 22050 or not np.isfinite(audio).all():
            raise ValueError(f"Invalid audio for {name}")
        values = soxr.resample(audio.mean(1), sr, RATE)
        yield rows[name], records, values


def main(args):
    torch.set_num_threads(3)
    archive = args.data / "SBCSAE.tar.gz"
    path = args.data / "SBCorpus.zip"
    fetch(TRANSCRIPTS, path, ANNOTATION_SHA)
    fetch(AUDIO, archive, AUDIO_SHA)
    encoder = speech_encoder(args.device)
    target = args.data / "wavlm"
    target.mkdir(exist_ok=True)
    rows = []
    with open_tar(archive, "r|gz", bufsize=524288) as files, ZipFile(path) as annotations:
        for row, records, audio in extract(files, annotations):
            name = row["meeting"]
            count = len(records)
            seconds = len(audio) / RATE
            last_end = max(r["end"] for r in records)
            records = [r for r in records if 0 <= r["start"] < r["end"] <= seconds]
            save = target / f"{name}.npy"
            if save.exists():
                features = np.load(save)
            else:
                features = speech_features(encoder, audio).astype(np.float16)
            if (
                features.shape != (int(np.ceil(seconds / TICK)), CHANNELS)
                or not np.isfinite(features).all()
            ):
                raise ValueError(f"Bad speech features for {name}")
            np.save(save, features)
            (args.data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            row.update(
                samples=len(audio),
                units=len(records),
                dropped_outside=count - len(records),
                ticks=len(features),
                tail_gap=round(seconds - last_end, 3),
            )
            rows.append(row)
            print(
                name,
                row["split"],
                len(records),
                count - len(records),
                round(seconds - last_end, 2),
                flush=True,
            )
    if {r["meeting"] for r in rows} != {f"SBC{n:03}" for n in ELIGIBLE} or len(rows) != len(ELIGIBLE):
        raise ValueError("Missing recording")
    (args.data / "manifest.json").write_text(
        json.dumps(sorted(rows, key=lambda r: r["meeting"]), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DIRECTORY)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    main(parser.parse_args())

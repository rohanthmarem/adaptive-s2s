import json
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch
from prepare_conversation import fetch, labels

from adaptive_s2s.conversation_model import TICK
from adaptive_s2s.conversation_speech import speech_encoder, speech_features
from adaptive_s2s.delivery_model import RATE

DIRECTORY = Path("data/conversation/icsi")
ARCHIVE = "ICSI_plus_NXT.zip"
REVISION = "ea358f7db63cd68c59b22d7990918f326480215f"
MIRROR = f"https://huggingface.co/datasets/aaronyee/icsi-meeting-corpus/resolve/{REVISION}/Signals"


def annotations(archive, name):
    events, excluded, speakers = [], [], set()
    for key in archive.namelist():
        if not key.startswith(f"ICSIplus/Segments/{name}."):
            continue
        speaker_file = Path(key).name.removesuffix(".segs.xml")
        words = list(ElementTree.fromstring(archive.read(f"ICSIplus/Words/{speaker_file}.words.xml")))
        positions = {item.attrib["{http://nite.sourceforge.net/}id"]: i for i, item in enumerate(words)}
        for segment in ElementTree.fromstring(archive.read(key)).iter("segment"):
            speaker = segment.attrib["participant"]
            speakers.add(speaker)
            left, right = float(segment.attrib["starttime"]), float(segment.attrib["endtime"])
            items = []
            for child in segment.findall("{http://nite.sourceforge.net/}child"):
                refs = re.findall(r"id\(([^)]+)\)", child.attrib["href"])
                items.extend(words[positions[refs[0]] : positions[refs[-1]] + 1])
            for item in items:
                if item.tag == "vocalsound" and "laugh" in item.get("description", ""):
                    if len(items) == 1 and right > left:
                        events.append((left, right, "laugh", speaker, ""))
                    else:
                        excluded.append((left, right, 0))
                if item.tag != "w" or item.get("c") != "W":
                    continue
                text = item.text or ""
                filler = text.lower() in {"uh", "um"}
                if item.get("starttime") and item.get("endtime"):
                    start, end = float(item.attrib["starttime"]), float(item.attrib["endtime"])
                    events.append((start, end, "filler" if filler else "word", speaker, text))
                elif filler:
                    excluded.append((left, right, 1))
    return sorted(events), excluded, sorted(speakers)


def main():
    torch.set_num_threads(3)
    path = DIRECTORY / ARCHIVE
    fetch(
        f"https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/{ARCHIVE}",
        path,
        "e4ab79a8b638bdd29121d744c452c680fe23791e406ffe5125e2f5b118923439",
    )
    digests = json.loads(Path(__file__).with_name("icsi_headsets.json").read_text())
    output = DIRECTORY / "wavlm"
    output.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = speech_encoder(device)
    results = []
    with ZipFile(path) as archive:
        for name, digest in digests.items():
            filename = f"{name}.interaction.wav"
            file = DIRECTORY / "audio" / filename
            fetch(f"{MIRROR}/{name}/{filename}", file, digest)
            events, excluded, speakers = annotations(archive, name)
            audio, rate = sf.read(file, dtype="float32")
            if rate != RATE or audio.ndim != 1 or max(e[1] for e in events) > len(audio) / rate + 0.1:
                raise ValueError(f"Unexpected audio for {name}")
            values = speech_features(encoder, audio).astype(np.float16)
            if not np.isfinite(values).all():
                raise ValueError(f"Bad speech features for {name}")
            target = labels(events, len(values))
            for start, end, dim in excluded:
                region = target[max(0, round(start / TICK)) : round(end / TICK) + 1, dim]
                region[region == 0] = -1
            np.save(output / f"{name}.npy", values)
            np.savez(DIRECTORY / f"{name}.npz", labels=target)
            (DIRECTORY / f"{name}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            results.append(
                {
                    "meeting": name,
                    "split": "test",
                    "speakers": speakers,
                    "samples": len(audio),
                    "ticks": len(target),
                    "events": (target == 1).sum(0).tolist(),
                    "uncertain": (target == -1).sum(0).tolist(),
                }
            )
            print(name, len(target), results[-1]["events"], flush=True)
    (DIRECTORY / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

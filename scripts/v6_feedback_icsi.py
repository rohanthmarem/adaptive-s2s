import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from policy_icsi import ID, causal_frames, interference, words_in
from prepare_ami_scenario import _norm_text
from prepare_icsi import ARCHIVE, DIRECTORY, annotations
from v6_boundaries import fingerprint
from v6_feedback import ICSI, PROTOCOL, ROOT, SPEC, bounds
from v6_involvement_data import parameters, recording

CONFIG = json.loads(ICSI.read_text())


def meeting_items(archive, name, events):
    overlap = {}
    for path in sorted(archive.namelist()):
        if not path.startswith(f"ICSIplus/DialogueActs/{name}.") or not path.endswith(".dialogue-acts.xml"):
            continue
        stem = Path(path).name.removesuffix(".dialogue-acts.xml")
        nodes = list(ElementTree.fromstring(archive.read(f"ICSIplus/Words/{stem}.words.xml")))
        index = {node.get(ID): i for i, node in enumerate(nodes)}
        for act in ElementTree.fromstring(archive.read(path)):
            tag, speaker = act.get("type"), act.get("participant")
            if not speaker or tag not in {CONFIG["positive"], CONFIG["negative"]}:
                continue
            words = words_in(act, nodes, index)
            if len(words) != 1 or not words[0].get("starttime") or not words[0].get("endtime"):
                continue
            word = _norm_text(words[0].text)
            if word not in SPEC["words"]:
                continue
            left, right = float(words[0].get("starttime")), float(words[0].get("endtime"))
            if speaker not in overlap:
                overlap[speaker] = interference(events, speaker)
            if overlap[speaker](left, right) or not (span := bounds(left, right)):
                continue
            a, b = span
            yield {"act": act.get(ID), "person": speaker, "team": name, "word": word,
                   "seconds": round(right - left, 4), "ticks": b - a, "target": int(tag == CONFIG["positive"])}, a, b


def prepare():
    rows, data = [], []
    settings = parameters()
    with ZipFile(DIRECTORY / ARCHIVE) as archive:
        for name, sha in sorted(settings["audio_sha256"].items()):
            path = recording(name)
            if fingerprint(path) != sha:
                raise ValueError("Changed ICSI recording")
            frames = causal_frames(path)
            events = annotations(archive, name)[0]
            for row, a, b in meeting_items(archive, name, events):
                if b * 4 > len(frames):
                    raise ValueError("Word outside recording")
                rows.append(row)
                data.append(frames[4*a:4*b].copy())
            print(name, len(rows), flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(ROOT / "icsi.npz", meta=json.dumps(rows), frames=np.concatenate(data), split="icsi",
             spec=fingerprint(PROTOCOL), transfer=fingerprint(ICSI), source=fingerprint(ICSI.with_name(CONFIG["collection"])))


if __name__ == "__main__":
    prepare()

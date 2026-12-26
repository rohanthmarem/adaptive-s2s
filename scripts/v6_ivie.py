import argparse
import hashlib
import json
import math
import re
from collections import Counter
from html import unescape
from pathlib import Path
from urllib import parse, request


BASE = Path(__file__).resolve().parents[1]
WORK = BASE / "out/encoder_v6/ivie"
LOCK = BASE / "experiments/encoder_v6/ivie_source.json"
ROOT = "https://www.phon.ox.ac.uk/files/apps/IViE/"
VARIETIES = ("Belfast", "Bradford", "Cambridge", "Dublin", "Leeds", "London", "Newcastle")


def fetch(path, params=None):
    data = parse.urlencode(params).encode() if params is not None else None
    with request.urlopen(ROOT + path, data=data, timeout=25) as res:
        if not res.url.startswith(ROOT):
            raise ValueError("Unexpected corpus origin")
        return res.read(24 << 20)


def sources():
    params = {f"variety[{i}]": value for i, value in enumerate(VARIETIES, 1)}
    params.update({"gender[1]": "m", "gender[2]": "f", "task[4]": "m", "task[5]": "f", "labonly": "labonly"})
    page = fetch("results.php", params).decode("latin1")
    keys = sorted(set(re.findall(r'href="audio/([bcdjlnp]-[cm][23]-[fm][1-9]_[1-9])\.wav"', page)))
    if len(keys) != 28 or any(f'href="labels/{k}.pms"' not in page for k in keys):
        raise ValueError("Unexpected set of labelled dialogues")
    return keys


def conditions():
    page = fetch("download1.php").decode("latin1")
    text = " ".join(unescape(re.sub("<[^>]*>", " ", page)).split())
    start = text.index("Conditions of use:")
    end = text.index("G. Kochanski.", start) + len("G. Kochanski.")
    paragraph = text[start:end]
    if "non-commercial" not in paragraph or "Copyright" not in paragraph:
        raise ValueError("Missing IViE conditions")
    return paragraph + "\n"


def points(data):
    result = {"P": [], "%": [], "#": []}
    last = 0.
    lines = data.decode("latin1").splitlines()
    for line in lines[lines.index("#") + 1:]:
        if not line.strip():
            continue
        fields = line.split()
        value = float(fields[0])
        if (not math.isfinite(value) or value < last or len(fields) not in {2, 3}
                or not fields[1].isdigit() or (len(fields) == 3 and fields[-1] not in result)):
            raise ValueError(f"Unrecognized prominence row {line!r}")
        last = value
        if len(fields) == 3:
            result[fields[-1]].append(value)
    if not result["P"]:
        raise ValueError("No prominence labels")
    return result


def training_ids(keys, test):
    if test not in keys or test[2] != "c":
        raise ValueError("Expected an unseen free conversation")
    return [k for k in keys if k[2] == "m" and k[0] != test[0]]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def obtain(work, path):
    target = work / path
    if not target.is_file():
        data = fetch(path)
        if path.endswith(".wav") and (data[:4] != b"RIFF" or data[8:12] != b"WAVE"):
            raise ValueError(f"Invalid audio for {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(target)
    return target


def index(work, keys):
    result = {}
    for key in keys:
        wav, pms = work / f"audio/{key}.wav", work / f"labels/{key}.pms"
        labels = points(pms.read_bytes())
        result[key] = {"audio": digest(wav), "pms": digest(pms), "marks": {k: len(v) for k, v in labels.items()}}
    return dict(source=ROOT + "search.php", terms=ROOT + "download1.php", guide=ROOT + "guide.html",
                terms_sha=digest(work / "Conditions.txt"), variety=list(VARIETIES), items=result)


def verify(work):
    locked = json.loads(LOCK.read_text())
    if index(work, sorted(locked["items"])) != locked:
        raise ValueError("IViE source changed")
    return list(locked["items"])


def run(work):
    work.mkdir(exist_ok=True, parents=True)
    (work / "Conditions.txt").write_text(conditions())
    keys = sources()
    for k in keys:
        obtain(work, f"labels/{k}.pms")
        obtain(work, f"audio/{k}.wav")
        print(k, flush=True)
    info = index(work, keys)
    if LOCK.exists():
        verify(work)
    (work / "ivie_source.json").write_text(json.dumps(info, indent=2) + "\n")
    for task in "mc":
        totals = Counter()
        for key in keys:
            if key[2] == task:
                totals.update(info["items"][key]["marks"])
        print(task, totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--work", type=Path, default=WORK)
    run(cli.parse_args().work)

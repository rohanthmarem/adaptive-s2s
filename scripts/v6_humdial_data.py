import argparse
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np

from scripts import v6_prosem as ps
from scripts.v6_cache import digest

CONFIG = ps.RESULTS / "humdial_plan.json"
PLAN = json.loads(CONFIG.read_bytes())
SOURCE = PLAN["source"]
ROOT = Path("out/encoder_v6/humdial")
AUDIO = ROOT / "audio"
INVENTORY = ROOT / "manifest.json"
FRAMES = ROOT / "signals.npz"
LOCK = ps.RESULTS / "humdial_inputs.json"
PREDICTIONS = ps.RESULTS / "humdial_predictions.json"
SCORE = ps.RESULTS / "humdial_test.json"
HOME = "https://huggingface.co/"
DATA = HOME + "datasets/" + SOURCE["dataset"] + "/resolve/" + SOURCE["revision"] + "/"
API = HOME + "api/datasets/" + SOURCE["dataset"] + "/tree/" + SOURCE["revision"] + "/"
FILE = re.compile(r"no_concat/(en|zh)/task4/((?:task1_\1_)?[0-9]{4})_[0-9]{4}_turn_01\.wav")
COUNT = SOURCE["n_per_language"]
N = COUNT * len(SOURCE["languages"])


def groups(path):
    match = FILE.fullmatch(path)
    if not match:
        raise ValueError("Unexpected task path")
    lang, prefix = match.groups()
    return lang, "task1" if prefix.startswith("task1_") else "original", prefix


def trees(lang, tree, pin):
    if len(tree) != COUNT:
        raise ValueError("Unexpected number of task recordings")
    entries = []
    for row in tree:
        p, n, h = row["path"], row["size"], row["lfs"]["oid"]
        if (
            row["type"] != "file"
            or n != row["lfs"]["size"]
            or type(n) is not int
            or not 44 < n <= 8_000_000
            or not re.fullmatch("[a-f0-9]{64}", h)
            or groups(p)[0] != lang
        ):
            raise ValueError("Invalid public task data")
        entries.append((p, n, h))
    entries.sort()
    if len({p for p, _, _ in entries}) != COUNT or len({h for _, _, h in entries}) != COUNT:
        raise ValueError("Duplicate public task recording")
    data = "".join(f"{p}\t{n}\t{h}\n" for p, n, h in entries)
    if ps.sha(data) != pin:
        raise ValueError("Changed task inventory")
    return entries


def fetch(url, maximum, attempts=3):
    for i in range(attempts):
        try:
            with urlopen(url, timeout=12) as r:
                if r.status != 200 or not r.geturl().startswith("https://"):
                    raise ValueError("Invalid task data response")
                content = r.read(maximum + 1)
                if len(content) > maximum:
                    raise ValueError("Oversized task data")
                return content
        except (HTTPError, URLError, TimeoutError, ConnectionError):
            if i + 1 == attempts:
                raise
            time.sleep(0.5 * (i + 1))


def download(item):
    path, size, sha = item
    groups(path)
    target = AUDIO / (sha + ".wav")
    if target.exists():
        if digest(target) != sha:
            raise ValueError("Changed local recording")
        return
    body = fetch(DATA + path, size)
    if len(body) != size or hashlib.sha256(body).hexdigest() != sha:
        raise ValueError("Failed waveform verification")
    with target.open("xb") as f:
        f.write(body)


def inventory():
    found = []
    for lang in SOURCE["languages"]:
        raw = fetch(API + "no_concat/" + lang + "/task4", 500_000)
        found.extend(trees(lang, json.loads(raw), SOURCE["sha256"][lang][1]))
    if len({r[2] for r in found}) != N:
        raise ValueError("Cross-language duplicate")
    return found


def pull():
    found = inventory()
    AUDIO.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(download, found)):
            if (i + 1) % 20 == 0:
                print(i + 1, "verified", flush=True)
    ps.write_json(INVENTORY, found)


def waveform(raw):
    import soundfile as sf

    from scripts.v6_language_features import normalize

    with sf.SoundFile(io.BytesIO(raw)) as stream:
        if (
            stream.channels != 1
            or stream.format not in {"WAV", "WAVEX"}
            or stream.samplerate < 8000
            or stream.samplerate > 96000
            or len(stream) > 45 * stream.samplerate
        ):
            raise ValueError("Unexpected public audio format")
        y = normalize(stream.read(dtype="float32"), stream.samplerate)
    if np.max(np.abs(y)) <= 0:
        raise ValueError("Silent recording")
    return y


def manifest():
    rows = json.loads(INVENTORY.read_bytes())
    if len(rows) != N:
        raise ValueError("Missing recordings")
    ordered = []
    for lang in SOURCE["languages"]:
        entries = [
            {"type": "file", "path": p, "size": n, "lfs": {"oid": s, "size": n}}
            for p, n, s in rows
            if groups(p)[0] == lang
        ]
        ordered.extend(trees(lang, entries, SOURCE["sha256"][lang][1]))
    if list(map(tuple, rows)) != ordered or len({s for _, _, s in rows}) != N:
        raise ValueError("Invalid recording order")
    return ordered


def inputs():
    return {
        "plan": ps.committed(CONFIG),
        "manifest": digest(INVENTORY),
        "loader": ps.committed(Path("scripts/v6_humdial_data.py")),
        "processor": ps.committed(Path("scripts/v6_language_features.py")),
        "features": ps.committed(Path("src/adaptive_s2s/causal_prosody.py")),
        "frames": digest(FRAMES),
    }


def extract():
    from scripts.v6_language_features import acoustics
    from scripts.v6_prosem_audio import publish

    rows = manifest()
    waves = []
    sizes = []
    for _, size, h in rows:
        raw = (AUDIO / (h + ".wav")).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != h:
            raise ValueError("Recording mismatch")
        waves.append(waveform(raw))
        sizes.append(len(waves[-1]))
    if len({hashlib.sha256(w).hexdigest() for w in waves}) != N:
        raise ValueError("Duplicate decoded audio")
    data = acoustics(waves)
    ticks = np.asarray(sizes, dtype=np.int64) // 1280
    if not np.array_equal(data["lengths"], ticks * 4):
        raise ValueError("Unexpected audio length")
    publish(FRAMES, {"ticks": ticks, "frames": data["states"].astype(np.float32)})
    metrics = {}
    for lang in SOURCE["languages"]:
        ids = [i for i, (p, _, _) in enumerate(rows) if groups(p)[0] == lang]
        metrics[lang] = {
            "n": len(ids),
            "seconds": sum(sizes[i] for i in ids) / 16000,
            "ticks": int(ticks[ids].sum()),
            "prefixes": len({groups(rows[i][0])[2] for i in ids}),
            "task1": sum(groups(rows[i][0])[1] == "task1" for i in ids),
            "bytes": sum(rows[i][1] for i in ids),
        }
    ps.write_json(LOCK, inputs() | {"summary": metrics})
    print(metrics)


def check():
    raw = ps.checked(LOCK, ps.committed(LOCK))
    if any(raw.get(k) != v for k, v in inputs().items()):
        raise ValueError("Changed acoustic data or extraction code")
    return manifest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pull", "extract"])
    args = parser.parse_args()
    if args.stage == "pull":
        ps.committed(CONFIG)
        pull()
    else:
        extract()

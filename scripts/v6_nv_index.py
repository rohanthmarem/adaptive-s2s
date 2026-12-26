import csv
import hashlib
import io
import json
import math
import re
import sqlite3
import tarfile
from collections import Counter
from pathlib import Path

from scripts.v6_cache import digest

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "experiments/encoder_v6/nv_protocol.json"
CFG = json.loads(DESIGN.read_bytes())
BASE = json.loads(DESIGN.with_name(CFG["audio"]).read_bytes())
SOURCE = ROOT / "out/encoder_v6/naturalvoices"
WORK = SOURCE.parent / "nv"
DATABASE = WORK / "aligned.db"
ARCHIVE = SOURCE / "NaturalVoices_VC_10%.tar.gz"
ANNOTATIONS = SOURCE / Path(CFG["annotation"]).name
CLIP = re.compile(r"(?:\./)?Scaling_10/(MSP-PODCAST_\d+)/(\1_\d+)\.flac")


def assign(recording):
    split = CFG["recording_split"]
    key = hashlib.sha256((split["salt"] + recording).encode()).digest()
    fold = int.from_bytes(key[:8], "big") % 10
    return next(tag for tag in ("train", "dev", "hold") if fold in split[tag])


def records(db):
    db.executescript("""
        create table clips (
            clip text primary key, recording text, phase text, seen integer, rate integer,
            samples integer, signature text, v real, a real, d real
        );
        create table audio (clip text primary key, flac blob);
    """)


def excerpt(db, name, data, licenses, known):
    import soundfile as sf

    if name.removeprefix("./").startswith("Test/"):
        return False
    code = CLIP.fullmatch(name)
    if not code:
        raise ValueError("Unexpected podcast path")
    show, clip = code.groups()
    if licenses.get(show) not in CFG["license"]:
        return False
    with sf.SoundFile(io.BytesIO(data)) as f:
        if f.channels != 1 or f.samplerate not in (16000, 44100) or not f.samplerate <= len(f) <= 300 * f.samplerate:
            raise ValueError(f"Unexpected audio format {clip}")
        sha = hashlib.sha256(data).hexdigest()
        entry = (clip, show, assign(show), int(clip in known), f.samplerate, len(f), sha)
    db.execute("insert into clips values(?,?,?,?,?,?,?,null,null,null)", entry)
    db.execute("insert into audio values(?,?)", (clip, data))
    return True


def align(db, row):
    clip = row["Document"] + "_" + row["Part Number"]
    current = db.execute("select rate,samples,v from clips where clip=?", (clip,)).fetchone()
    if current is None:
        return False
    rate, samples, prior = current
    if prior is not None:
        raise ValueError("Duplicate annotations")
    values = [float(row[name]) for name in CFG["targets"]]
    if not all(map(math.isfinite, values)):
        raise ValueError("Expected finite teacher predictions")
    seconds = float(row["total time"])
    if not math.isfinite(seconds) or abs(samples / rate - seconds) > 0.001:
        raise ValueError(f"Annotation duration mismatch for {clip}")
    if row["NUM_SPKS"] != "1":
        raise ValueError("Unexpected speaker count")
    db.execute("update clips set v=?, a=?, d=? where clip=?", (*values, clip))
    return True


def verify():
    files = {ARCHIVE: BASE["archive"], SOURCE / "audio_license.csv": BASE["license_sha"],
             ANNOTATIONS: CFG["digest"], SOURCE / "manifest.json": BASE["manifest_sha"]}
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f"Source changed for {path.name}")


def populate(db):
    with (SOURCE / "audio_license.csv").open(newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        next(reader)
        licenses = dict(reader)
    windows = json.loads((SOURCE / "manifest.json").read_bytes())["blocks"]
    known = {w["clip"] for b in windows for w in b["windows"]}
    records(db)
    counts = Counter()
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        while member := archive.next():
            archive.members.clear()
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            if member.size > 16_000_000:
                raise ValueError("Unexpected file size")
            if member.name.removeprefix("./").startswith("Test/"):
                counts["excluded_test"] += 1
                continue
            with archive.extractfile(member) as stream:
                keep = excerpt(db, member.name, stream.read(), licenses, known)
            counts["utterances" if keep else "excluded_license"] += 1
            if keep and counts["utterances"] % 5000 == 0:
                db.commit()
                print("Indexed", counts["utterances"], flush=True)
    db.commit()
    if any(BASE["counts"][k] != v for k, v in counts.items()) or counts["utterances"] != BASE["counts"]["utterances"]:
        raise ValueError("Unexpected release sizes")
    if db.execute("select sum(seen) from clips").fetchone()[0] != BASE["n_clips"]:
        raise ValueError("Unexpected pretraining overlap")
    shows = [name for name, in db.execute("select distinct recording from clips")]
    if len(shows) != len({int(name.split("_")[-1]) for name in shows}):
        raise ValueError("Ambiguous numeric podcast identifier")


def annotate(db):
    with tarfile.open(ANNOTATIONS, "r|gz") as archive:
        member = archive.next()
        if not member.name.endswith("Scaling_100%.csv"):
            raise ValueError("Wrong annotation table")
        with archive.extractfile(member) as stream:
            for row in csv.DictReader(line.decode("utf-8-sig") for line in stream):
                align(db, row)
    if db.execute("select count(*) from clips where v is null or a is null or d is null").fetchone()[0]:
        raise ValueError("Unlabeled segments")
    if db.execute("select 1 from clips group by signature having count(distinct phase)>1 limit 1").fetchone():
        raise ValueError("Audio spans supervised partitions")
    db.commit()


def counts(db):
    return {
        k: {"clips": n, "documents": docs, "seen_unlabeled": seen, "hours": hours}
        for k, n, docs, seen, hours in db.execute(
            "select phase,count(*),count(distinct recording),sum(seen),sum(1.0*samples/rate)/3600 "
            "from clips group by phase"
        )
    }


def build():
    WORK.mkdir(exist_ok=True)
    receipt = WORK / "index.json"
    stamp = {"design": digest(DESIGN), "audio": digest(DESIGN.with_name(CFG["audio"])),
             "script": digest(Path(__file__))}
    if DATABASE.exists() and receipt.is_file():
        existing = json.loads(receipt.read_bytes())
        if existing["inputs"] != stamp or existing["database"] != digest(DATABASE):
            raise ValueError("Stale aligned corpus")
        return existing
    verify()
    part = DATABASE.with_suffix(".partial")
    part.unlink(missing_ok=True)
    db = sqlite3.connect(part)
    try:
        populate(db)
        annotate(db)
        summary = counts(db)
    finally:
        db.close()
    report = {"inputs": stamp, "database": digest(part), "partitions": summary}
    part.replace(DATABASE)
    receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    print(build()["partitions"], flush=True)

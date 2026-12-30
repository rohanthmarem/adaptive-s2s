import argparse
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_acts_source as source
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

HOME = source.ROOT.parent / "acts_clean"
PLAN = source.PLAN.with_name("acts_clean_plan.json")
VETO = PLAN.with_name("acts_veto.json")
LEDGER = PLAN.with_name("acts_clean_inputs.json")
PROTOCOL = "3ea589a43b3e43a6c62063962b895a854296d79a1bc8cf2db135d312c7cb362a"
STOP = "f104f6068ea556eb78b85b6c3f987d183187075ac117cb47d3da0ed78303b306"
KEYS = ("WAV", "PCM", "prefix")


def binding():
    prior = committed(VETO)
    spec = committed(PLAN)
    if (
        prior["scored"]
        or prior["trained"]
        or prior["capture"]
        or prior["status"] != "vetoed"
        or pin(VETO) != STOP
        or pin(PLAN) != PROTOCOL
        or prior["binding"] != spec["inherited"]
        or source.signature() != spec["inherited"]
        or source.LEDGER.exists()
    ):
        raise ValueError("P54C requires unchanged original veto")
    return {
        "prior": STOP,
        "plan": PROTOCOL,
        "source": pin(Path("scripts/v6_acts_clean.py")),
    }


def mask(rows, domains):
    n = len(rows)
    group = np.array([x.actor * 16 + x.phrase for x in rows])
    if (
        set(domains) != set(KEYS)
        or any(len(v) != n for v in domains.values())
        or sorted(zip(group, (x.act for x in rows)))
        != [(g, a) for g in np.unique(group) for a in range(3)]
    ):
        raise ValueError("Incomplete P54C collision census")
    actors = set()
    excluded = set()
    stats = {k: {} for k in ("groups", "rows_in_repeated_groups", "cross_split_groups")}
    for key in KEYS:
        matches = defaultdict(list)
        for i, sha in enumerate(domains[key]):
            if key == "prefix" and sha is None:
                continue
            if type(sha) is not bytes or len(sha) != 32:
                raise ValueError("Missing waveform fingerprint")
            matches[sha].append(i)
        repeated = [ids for ids in matches.values() if len(ids) > 1]
        stats["groups"][key] = len(repeated)
        stats["rows_in_repeated_groups"][key] = sum(map(len, repeated))
        stats["cross_split_groups"][key] = sum(
            len({rows[i].split for i in ids}) > 1 for ids in repeated
        )
        for ids in repeated:
            keys = {rows[i].actor for i in ids}
            if len(keys) > 1:
                actors.update(keys)
            excluded.update(ids)
    long = np.array([v is not None for v in domains["prefix"]])
    blocked = np.array([i in excluded or x.actor in actors for i, x in enumerate(rows)])
    allowed = source.whole(group, long & ~blocked)
    for values in domains.values():
        if len({v for v, ok in zip(values, allowed) if ok}) != int(allowed.sum()):
            raise ValueError("Residual collision")
    stats.update(
        actors_cross_key=len(actors),
        short=int((~long).sum()),
        involved_rows=len(excluded),
    )
    return allowed, stats


def convert(rows, files, destination, decode=source.decode):
    index = {x.name: i for i, x in enumerate(rows)}
    native = np.empty(len(rows), bool)
    domains = {k: [None] * len(rows) for k in KEYS}
    formats = Counter()
    short = 0
    width = source.SAMPLES * 4
    with destination.open("xb") as output:
        output.truncate(width * len(rows))
        for name, raw in files:
            audio = decode(raw)
            formats[audio.rate, audio.channels] += 1
            short += audio.samples is None
            i = index.pop(name, None)
            if i is None:
                continue
            native[i] = audio.native
            domains["WAV"][i] = source.sha(raw)
            domains["PCM"][i] = audio.pcm
            if audio.samples is not None:
                domains["prefix"][i] = source.sha(audio.samples)
                output.seek(i * width)
                output.write(audio.samples)
        if index:
            raise ValueError("Incomplete P54C conversion")
        valid, stats = mask(rows, domains)
        for i in np.flatnonzero(~valid):
            output.seek(int(i) * width)
            output.write(bytes(width))
    group = np.array([x.actor * 16 + x.phrase for x in rows])
    headers = {
        "PCM32LE": [[r, c, n] for (r, c), n in sorted(formats.items())],
        "below_960ms": short,
    }
    return valid, source.whole(group, native), stats, headers


def build(folder):
    rows, names = source.catalogue(source.ARCHIVE)
    valid, native, stats, headers = convert(
        rows, source.audio_files(source.ARCHIVE, names), folder / "mono.f32"
    )
    if not stats["groups"]["WAV"]:
        raise ValueError("Original P54 veto did not reproduce")
    expected = committed(source.PLAN)["headers"]
    if any(expected[k] != v for k, v in headers.items()):
        raise ValueError("Changed source formats")
    meta = source.tables(rows, valid, native)
    for k, v in meta.items():
        with (folder / (k + ".npy")).open("xb") as out:
            np.save(out, v, allow_pickle=False)
    result = {}
    spec = committed(source.SPEC)["split"]
    for split in source.SPLITS:
        selected = np.array([x.split == split for x in rows])
        size = int(selected.sum())
        if size != spec[split]["rows"]:
            raise ValueError("Changed P54C cohort")
        active = selected & valid
        result[split] = {
            "rows": size,
            "usable": int(active.sum()),
            "native_usable": int((active & native).sum()),
            "actors_with_data": len(np.unique(meta["actor"][active])),
            "excluded_triplets": int((selected & ~valid).sum()) // 3,
        }
    return {
        "study": "P54C",
        "headers": headers,
        "counts": result,
        "collisions": stats,
        "files": source.digests(folder),
    }


def sealed():
    record = committed(LEDGER)
    folder = HOME / "inputs"
    if (
        record["study"] != "P54C"
        or record["binding"] != binding()
        or folder.is_symlink()
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
        or source.digests(folder) != record["files"]
    ):
        raise ValueError("Changed P54C inputs")
    return record


def prepare(replay):
    inputs = HOME / "inputs"
    before = binding()
    if replay:
        original = sealed()
    elif inputs.exists() or LEDGER.exists():
        raise FileExistsError("Existing P54C preparation")
    HOME.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        new = Path(tmp) / "staging"
        new.mkdir(mode=0o700)
        report = build(new) | {"binding": before}
        if binding() != before:
            raise ValueError("P54C protocol drift during conversion")
        if replay:
            if report != original:
                raise ValueError("Waveform replay mismatch")
        else:
            new.rename(inputs)
            write_once(LEDGER, report)
    print(
        "verified" if replay else "prepared",
        report["counts"],
        report["collisions"],
        report["files"]["mono.f32"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("prepare", "replay"))
    prepare(cli.parse_args().stage == "replay")

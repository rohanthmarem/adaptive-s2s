import json
import os
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from . import PLAN, check, digest, io, load, persist, sha
from .archive import signature, text_id


PRIOR = PLAN["local_inputs"]


def track_id(track):
    return signature(3, 1, track.rate, 64, track.frames, track.sha.hex())


def conversions(raw, track, needed):
    import numpy as np

    kinds = needed.get((track.rate, track.frames), ())
    if not kinds:
        return []
    signal = np.frombuffer(raw, dtype="<f8", count=track.frames, offset=len(raw) - track.frames * 8)
    result = set()
    if (3, 32) in kinds:
        with np.errstate(over="ignore"):
            audio = signal.astype("<f4")
        if np.isfinite(audio).all():
            result.add(signature(3, 1, track.rate, 32, track.frames, sha(audio)))
    if (1, 16) in kinds:
        scaled = np.clip(signal, -1.0, 1.0) * 32768.0
        for convert in np.rint, np.floor, np.trunc:
            clip = np.clip(convert(scaled), -32768, 32767).astype("<i2")
            result.add(signature(1, 1, track.rate, 16, track.frames, sha(clip)))
    return sorted(result)


def official_rows(f64, stream, reader, needed, guard):
    rows = []
    for name, raw in f64.official(stream):
        guard()
        track = f64.parse(raw)
        member = f64.pcm.identify(reader, name)
        rows.append([
            track.rate, track.frames, track.sha.hex(), list(member) if member else None,
            conversions(raw, track, needed),
        ])
    check(stream.tell() == os.fstat(stream.fileno()).st_size and rows, "official_size")
    return rows


def checkpoint(root, index, binding, writer):
    if root is None:
        return writer()
    path = root / f"original-{index:02}.json"
    if not io.local(path).exists():
        rows = writer()
        persist(path, {"binding": binding, "rows": rows, "sha256": digest([binding, rows])})
    sealed = load(path, 4 << 20)
    check(
        set(sealed) == {"binding", "rows", "sha256"} and sealed["binding"] == binding and
        digest([binding, sealed["rows"]]) == sealed["sha256"], "original_resume",
    )
    return sealed["rows"]


def original_index(f64, deliveries, needed, root, binding, guard):
    hits = defaultdict(list)
    rates = defaultdict(set)
    variants = defaultdict(set)
    count = unknown = archives = 0
    for reader, group in deliveries.items():
        for role, stream in group.items():
            guard()
            pin = digest([binding, archives, reader, role])
            rows = checkpoint(
                root, archives, pin, lambda: official_rows(f64, stream, reader, needed, guard),
            )
            archives += 1
            for rate, frames, payload, label, changes in rows:
                track = f64.Identity(rate, frames, bytes.fromhex(payload))
                count += 1
                unknown += int(label is None)
                hits[track].append((reader, role, tuple(label) if label else None))
                rates[track.sha].add(rate)
                for changed in changes:
                    variants[changed].add(track_id(track))
    check(archives == PRIOR["n_archives"] and count == PRIOR["n_original"], "official_count")
    evidence = {"official": count, "invalid_official": 0, "unknown_official": unknown, "invalid_source": 0}
    return hits, rates, variants, evidence


def compare_prior(f64, old, annotations, transcripts, hits, rates, evidence, guard):
    with zipfile.ZipFile(old) as z:
        counts, links = f64.source.inspect(z)
        check(counts == annotations["counts"] and len(links) == PRIOR["scripts"], "aeq_counts")
        check(sha(z.read(f64.source.JSON)) == annotations["annotations"], "aeq_annotations")
        check(sha(json.dumps(links, sort_keys=True).encode()) == annotations["links"], "aeq_links")
        rows = f64.source.records(z)
        original = {}
        for key, (track, label) in f64.linked(z, links):
            guard()
            check(track and key not in original, "aeq_track")
            original[key] = (track, label)
    copies = Counter(track.sha for track, _ in original.values())
    check(len(original) == len(copies) == PRIOR["aeq_linked"], "aeq_coverage")
    resolved = {}
    by_rate = {role: Counter() for role in PRIOR["roles"]}
    for key, (track, label) in original.items():
        resolved[key] = f64.resolve(key, track, label, hits.get(track, ()), copies, rates, set())
        by_rate[key[1]][str(track.rate)] += 1
    evidence["rates_hz"] = {k: dict(v) for k, v in by_rate.items()}
    groups = f64.base.assemble(rows, links, transcripts, resolved)
    summary = f64.base.summarize(groups)
    proof = io.json_object(io.read(Path(PRIOR["bindings"]), 128 << 10))
    check(evidence == proof["audio"] and all(proof[k] == v for k, v in summary.items()), "joint_proof")
    origin_rows = []
    aeq = {}
    p40 = set()
    for group in groups:
        check(group.joint and group.full_id, "aeq_script")
        n = group.number
        script = text_id(transcripts[group.raw["id"]])
        for role in PRIOR["roles"]:
            k = n, role
            item = resolved[k]
            check(item.speaker and not item.issues and item.matches == 1 and script, "aeq_origin")
            origin_rows.append([n, role, links[n][role], item.speaker, item.rate, item.frames])
            identity = track_id(original[k][0])
            aeq[identity] = (script, digest(group.raw["id"]))
            if role != PRIOR["unused_in_p40"]:
                p40.add(identity)
    listen = io.json_object(io.read(Path(PRIOR["p40"]), 128 << 10))
    check(len(p40) == PRIOR["p40_evaluated"] and len(aeq) == PRIOR["aeq_linked"], "p40_counts")
    check(digest([g.number for g in groups]) == listen["numbers_sha256"], "p40_scripts")
    check(digest(origin_rows) == listen["origins_sha256"], "p40_originals")
    return aeq, p40


class Index:
    def __init__(self, hits, rates, variants, aeq, p40, transcripts):
        self.native = {}
        for track, choices in hits.items():
            key = track_id(track)
            if len(choices) > 1 or len(rates[track.sha]) != 1:
                self.native[key] = {"status": "ambiguous", "reader_count": len({c[0] for c in choices})}
                continue
            reader, role, member = choices[0]
            item = {"reader": digest(reader), "rate": track.rate}
            if member and member[1] == role:
                item.update(status="identified", role=role, number=member[0])
            else:
                item["status"] = "unknown_role"
            self.native[key] = item
        self.transcripts = defaultdict(set)
        for full_id, words in transcripts.items():
            self.transcripts[int(full_id[-4:]), text_id(words)].add(digest(full_id))
        self.variants = variants
        self.aeq = aeq
        self.p40 = p40
        self.scripts = {script for script, _ in aeq.values()}
        self.p40_scripts = {aeq[identity][0] for identity in p40}

    def lookup(self, audio, declared=None):
        if not audio:
            return {"status": "unreadable"}
        identity = audio["id"]
        if identity not in self.native:
            candidates = self.variants.get(identity, ())
            if not candidates:
                return {"status": "unmatched"}
            if len(candidates) != 1:
                return {"status": "ambiguous_recode"}
            source = next(iter(candidates))
            return {
                "status": "recode_only", "recode_aeq": source in self.aeq, "recode_p40": source in self.p40,
                "diagnostic": self.lookup({"id": source}, declared),
            }
        result = self.native[identity].copy()
        if identity in self.aeq:
            script, full = self.aeq[identity]
            result.update(
                aeq=True, p40=identity in self.p40, script=script, full=full, source="aeq_arctic",
                contradicts=bool(declared and script != declared),
            )
        elif declared and "number" in result:
            candidates = self.transcripts.get((result["number"], declared), ())
            if len(candidates) == 1:
                result.update(script=declared, full=next(iter(candidates)), source="declared_arctic")
            elif candidates:
                result["source"] = "ambiguous_series"
            else:
                result["source"] = "unconfirmed"
        return result

    def annotate(self, row):
        item = self.lookup(row["user"], row["utterance"])
        item["declared_aeq"] = row["utterance"] in self.scripts
        item["script_aeq"] = item.get("script") in self.scripts
        item["declared_p40"] = row["utterance"] in self.p40_scripts
        item["script_p40"] = item.get("script") in self.p40_scripts
        return row | {"origin": item, "options": [self.lookup(v) for v in row["menu"]]}


def annotate(rows, root, binding, guard):
    from scripts import v6_aeq_f64 as f64

    guard()
    plan, provenance, previous, _ = f64.base._configuration()
    needed = defaultdict(set)
    for row in rows:
        for view in [row["user"], *row["menu"]]:
            if view and view["channels"] == 1:
                needed[view["rate"], view["frames"]].add((view["kind"], view["bits"]))
    with ExitStack() as stack:
        pin = previous["source"]
        old = f64.base._pinned(stack, f64.source.ARCHIVE, pin["bytes"], pin["sha256"])
        guard()
        deliveries, transcripts = f64.base._official(stack, plan, provenance)
        guard()
        hits, rates, variants, evidence = original_index(f64, deliveries, needed, root, binding, guard)
        aeq, p40 = compare_prior(f64, old, previous, transcripts, hits, rates, evidence, guard)
    index = Index(hits, rates, variants, aeq, p40, transcripts)
    return [index.annotate(row) for row in rows]

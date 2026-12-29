import hashlib
import json
import os
import re
import stat
import sys
import zipfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations

try:
    from scripts import v6_aeq_pcm as pcm
    from scripts import v6_aeq_source as source
except Exception:
    if __name__ == "__main__":
        raise SystemExit("AEQ match rejected") from None
    raise ValueError("AEQ match rejected") from None

RESULT = source.EXP / "aeq_match.json"
ROLES = pcm.QUARTET
SERIES = {"a": 593, "b": 539}
MIRRORS = ("cmuarctic.url.data", "cmuarctic.secondary.data")
BLOBS = {
    "experiments/encoder_v6/aeq_match_plan.json": (2339, "6af2e498e06fe346446cc8657fbcb10c2c5f33f1"),
    "experiments/encoder_v6/aeq_provenance_plan.json": (3968, "1f2d2f8f8565fcdf079ae42cfb517e67a8a6d5bc"),
    "experiments/encoder_v6/aeq_source.json": (2018, "66188a7700632cac5fa6b0979faea98ec0e3cbc9"),
    "scripts/v6_aeq_pcm.py": (13670, "d1ebb944106d87e4feafa4f39ddee57e207534be"),
    "tests/test_v6_aeq_pcm.py": (7803, "a7070c89af9ac1f7ac9eb49f0c815423c8a00cb6"),
}


def _require(ok):
    if not ok:
        raise ValueError("AEQ match rejected")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _configuration():
    frozen, files = {}, {}
    for name, (size, blob) in BLOBS.items():
        path = source.BASE / name
        _require(path.is_file() and not path.is_symlink() and path.stat().st_size == size)
        data = path.read_bytes()
        payload = f"blob {size}\0".encode() + data
        _require(hashlib.sha1(payload, usedforsecurity=False).hexdigest() == blob)
        files[name] = _sha(data)
        if path.suffix == ".json":
            frozen[path.name] = json.loads(data, object_pairs_hook=source.unique)
    plan = frozen["aeq_match_plan.json"]
    provenance = frozen[plan["provenance"]]
    previous = frozen["aeq_source.json"]
    _require(plan["arctic"]["scripts"] == SERIES and plan["arctic"]["count"] == sum(SERIES.values()))
    _require(plan["roles"] == source.CONDITIONS and previous["source"] == source.SOURCE["source"])
    _require(plan["count"] == previous["counts"]["complete"] == 109 and plan["deliveries"] == 436)
    for name in (*previous["files"], "scripts/v6_aeq_match.py", "tests/test_v6_aeq_match.py"):
        path = source.BASE / name
        _require(path.is_file() and not path.is_symlink() and name not in files)
        files[name] = source.digest(path)
        if name in previous["files"]:
            _require(previous["files"][name] == files[name])
    return plan, provenance, previous, files


def parse_transcripts(data):
    _require(type(data) is bytes and 0 < len(data) <= 77059)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("AEQ match rejected") from None
    lines = text.replace("\r\n", "\n").removesuffix("\n").split("\n")
    _require(len(lines) == sum(SERIES.values()))
    result = {}
    for line in lines:
        row = re.fullmatch(r'\( (arctic_([ab])([0-9]{4})) "([^"\\]+)" \)', line)
        _require(row and 1 <= int(row[3]) <= SERIES[row[2]] and row[1] not in result)
        _require(row[4].isprintable() and source.normalized(row[4]))
        result[row[1]] = row[4]
    return result


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _pinned(stack, path, size, digest):
    _require(path.resolve(strict=True) == path and path.is_file())
    file = stack.enter_context(path.open("rb"))
    info = os.fstat(file.fileno())
    _require(stat.S_ISREG(info.st_mode) and info.st_size == size > 0)
    _require(hashlib.file_digest(file, "sha256").hexdigest() == digest)
    file.seek(0)

    def unchanged():
        _require(_signature(path.lstat()) == _signature(info) == _signature(os.fstat(file.fileno())))

    stack.callback(unchanged)
    return file


def _official(stack, plan, provenance):
    official = provenance["official"]
    root = source.BASE / provenance["local"]
    entries, hashes = official["entries"], plan["hashes"]
    names = [entry["file"] for entry in entries]
    _require(len(entries) == plan["archives"] and sum(e["bytes"] for e in entries) == official["total_bytes"])
    _require(len({name.casefold() for name in names}) == len(entries))
    _require(set(hashes) == set(names) | set(MIRRORS))
    _require(len(set(hashes.values())) == len(entries) + 1 and hashes[MIRRORS[0]] == hashes[MIRRORS[1]])
    roles = {v: k for k, v in plan["roles"].items()}
    deliveries = {}
    for item in entries:
        name = item["file"]
        pair = re.fullmatch(r"([a-z]+)_([A-Za-z]+)\.tar\.gz", name)
        _require(pair and pair[2] in roles)
        group, role = deliveries.setdefault(pair[1], {}), roles[pair[2]]
        _require(role not in group)
        group[role] = _pinned(stack, root / name, item["bytes"], hashes[name])
    size = provenance["transcript"]["bytes"]
    _require(0 < size <= 77059)
    first, second = [_pinned(stack, root / k, size, hashes[k]).read(size + 1) for k in MIRRORS]
    _require(first == second and len(first) == size)
    return deliveries, parse_transcripts(first)


@dataclass(frozen=True, repr=False)
class Group:
    number: int
    links: dict[str, str]
    raw: dict
    transcript: str | None
    full_id: bool
    text_match: bool
    identities: dict[str, pcm.Identity]

    @property
    def complete(self):
        return all(v.speaker is not None for v in self.identities.values())

    @property
    def joint(self):
        return self.complete and self.text_match

    @property
    def single_speaker(self):
        return self.complete and len({v.speaker for v in self.identities.values()}) == 1


def assemble(rows, links, transcripts, identities):
    by_number = {source.number(row["id"]): row for row in rows}
    _require(len(rows) == len(by_number) > 0 and by_number.keys() == links.keys())
    _require(identities.keys() == {(n, r) for n in by_number for r in ROLES})
    names = [name.casefold() for group in links.values() for name in group.values()]
    _require(len(names) == len(set(names)))
    groups = []
    for n in sorted(by_number):
        _require(links[n].keys() == set(ROLES))
        row = by_number[n]
        transcript = transcripts.get(row["id"])
        exact = transcript is not None
        equal = exact and source.normalized(row["text"]) == source.normalized(transcript)
        linked = {r: identities[n, r] for r in ROLES}
        for role, record in linked.items():
            _require(set(record.issues) <= set(pcm.PRIORITY))
            if record.speaker is not None:
                _require(record.matches == 1 and not record.issues and record.member_id == n)
                _require(record.archive_role == record.member_role == role)
            else:
                _require(record.issues)
        groups.append(Group(n, links[n], row, transcript, exact, equal, linked))
    return tuple(groups)


def _pairs(groups, contrasts):
    counts = Counter(total=0, same=0, different=0, unresolved=0,
                     joint_same=0, joint_different=0, joint_unresolved=0)
    for group in groups:
        for a, b in contrasts:
            one, two = group.identities[a].speaker, group.identities[b].speaker
            status = "unresolved" if None in (one, two) else ("same" if one == two else "different")
            counts["total"] += 1
            counts[status] += 1
            counts["joint_" + (status if group.text_match else "unresolved")] += 1
    return dict(counts)


def _alignment(groups, roles):
    counts = Counter(attempts=0, exact_pcm=0, unique_pcm=0, resolved=0, unresolved=0,
                     full_id=0, text_match=0, full_id_resolved=0, joint=0, aligned_unresolved=0)
    issues, first = Counter(), Counter()
    for group in groups:
        for role in roles:
            record = group.identities[role]
            resolved = record.speaker is not None
            counts["attempts"] += 1
            counts["exact_pcm"] += int(record.matches > 0)
            counts["unique_pcm"] += int(record.matches == 1)
            counts["resolved"] += int(resolved)
            counts["unresolved"] += int(not resolved)
            counts["full_id"] += int(group.full_id)
            counts["text_match"] += int(group.text_match)
            counts["full_id_resolved"] += int(resolved and group.full_id)
            counts["joint"] += int(resolved and group.text_match)
            counts["aligned_unresolved"] += int(not resolved and group.text_match)
            issues.update(record.issues)
            if record.issues:
                first[record.issues[0]] += 1
    return {**counts, "issues": dict(issues), "first_failure": dict(first)}


def _patterns(groups):
    assignments = [tuple(g.identities[r].speaker for r in ROLES) for g in groups]
    shapes = Counter("+".join(map(str, sorted(Counter(a).values(), reverse=True))) for a in assignments)
    return {
        "groups": len(assignments),
        "speaker_multiplicities": dict(shapes),
        "distinct_role_assignments": len(set(assignments)),
        "most_frequent_assignment_groups": max(Counter(assignments).values(), default=0),
        "speakers": len({s for row in assignments for s in row}),
        "roles_with_one_speaker": sum(len(set(col)) == 1 for col in zip(*assignments)),
        "role_modal_speaker_matches": sum(max(Counter(col).values()) for col in zip(*assignments)),
    }


def summarize(groups):
    _require(groups)
    valid = [r for g in groups for r in g.identities.values() if r.frames is not None]
    complete = [g for g in groups if g.complete]
    joint = [g for g in groups if g.joint]
    contrasts = tuple(combinations(ROLES, 2))
    failures = Counter()
    for group in groups:
        if not group.complete:
            failures["unresolved_pcm"] += 1
        elif not group.full_id:
            failures["missing_full_id"] += 1
        elif not group.text_match:
            failures["transcript_disagreement"] += 1
        elif not group.single_speaker:
            failures["speaker_change"] += 1
    return {
        "source_audio": {
            "valid_headers": len(valid), "invalid_headers": len(groups) * 4 - len(valid),
            "rates_hz": dict(Counter(str(r.rate) for r in valid)),
            "channels": dict(Counter(str(r.channels) for r in valid)),
            "bits": dict(Counter(str(r.bits) for r in valid)),
            "whole_seconds": dict(Counter(str(r.frames // r.rate) for r in valid)),
        },
        "groups": {
            "scripts": len(groups),
            "full_id": sum(g.full_id for g in groups),
            "missing_full_id": sum(not g.full_id for g in groups),
            "text_match": sum(g.text_match for g in groups),
            "text_disagreement": sum(g.full_id and not g.text_match for g in groups),
            "pcm_complete": len(complete),
            "full_id_pcm_complete": sum(g.full_id for g in complete),
            "joint": len(joint),
            "joint_single_speaker": sum(g.single_speaker for g in joint),
            "joint_mixed_speaker": sum(not g.single_speaker for g in joint),
            "first_failure": dict(failures),
            "all_aligned_same_speaker": all(g.joint and g.single_speaker for g in groups),
        },
        "deliveries": _alignment(groups, ROLES),
        "roles": {role: _alignment(groups, (role,)) for role in ROLES},
        "pairs": _pairs(groups, contrasts),
        "role_pairs": {a + "_" + b: _pairs(groups, [(a, b)]) for a, b in contrasts},
        "patterns": {"pcm_complete": _patterns(complete), "joint": _patterns(joint)},
    }


def _collect():
    plan, provenance, previous, files = _configuration()
    with ExitStack() as stack:
        pin = previous["source"]
        archive = _pinned(stack, source.ARCHIVE, pin["bytes"], pin["sha256"])
        deliveries, transcripts = _official(stack, plan, provenance)
        with zipfile.ZipFile(archive) as z:
            counts, links = source.inspect(z)
            _require(counts == previous["counts"] and len(links) == plan["count"])
            _require(_sha(z.read(source.JSON)) == previous["annotations"])
            _require(_sha(json.dumps(links, sort_keys=True).encode()) == previous["links"])
            rows = source.records(z)
            audit, identities = pcm.match(z, links, deliveries)
        _require(len(identities) == plan["deliveries"])
        _require(all(f.tell() == os.fstat(f.fileno()).st_size for d in deliveries.values() for f in d.values()))
        groups = assemble(rows, links, transcripts, identities)
    summary = summarize(groups)
    _require(summary["deliveries"]["resolved"] == audit["resolved"])
    _require(summary["pairs"]["same"] == audit["same_speaker_pairs"])
    _require(summary["groups"]["pcm_complete"] == audit["complete_groups"])
    _require(summary["deliveries"]["issues"] == audit["issues"])
    result = {
        "schema": 1, "study": "aeq_match", "files": files,
        "inputs": {
            "source_zip_bytes": pin["bytes"], "transcript_bytes_per_copy": provenance["transcript"]["bytes"],
            "official_archives": plan["archives"], "official_bytes": provenance["official"]["total_bytes"],
            "mirror_copies": 2, "mirrors_identical": True, "transport": "HTTP",
            "authenticated": False, "transcript_rows": len(transcripts), "series": SERIES,
        },
        "pcm": {key: value for key, value in audit.items() if key != "speaker_counts"},
        **summary,
        "spoken_words_verified": False, "model_access": False, "evaluation": False, "promotion": False,
    }
    return result, groups


def collect():
    try:
        return _collect()
    except Exception:
        pass
    raise ValueError("AEQ match rejected")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        _require(args in ([], ["--verify"]) and not RESULT.is_symlink())
        verify = bool(args)
        _require(RESULT.is_file() if verify else not RESULT.exists())
        result, _ = collect()
        raw = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        if verify:
            _require(RESULT.stat().st_size == len(raw) and RESULT.read_bytes() == raw)
        else:
            with RESULT.open("xb") as target:
                _require(target.write(raw) == len(raw))
    except Exception:
        raise SystemExit("AEQ match rejected") from None
    print("AEQ match verified" if verify else "AEQ match recorded")


if __name__ == "__main__":
    main()

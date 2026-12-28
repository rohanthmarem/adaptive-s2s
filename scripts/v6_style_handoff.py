from __future__ import annotations

import re
import secrets
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath

from scripts.reasoning_direct_store import require, sha
from scripts.reasoning_styletalk import canonical
from scripts.reasoning_styletalk_audio import key_for
from scripts.reasoning_styletalk_release import effective_size, examine


@dataclass(frozen=True)
class Audit:
    roots: dict
    blocked: dict
    counts: dict

    @property
    def effective(self):
        return self.counts["2"]["effective"]


@dataclass(frozen=True)
class Handoff:
    requests: list
    by_key: dict
    private: list


def media_path(name):
    require(name and "\\" not in name and "\0" not in name, "path")
    path = PurePosixPath(name)
    require(not path.is_absolute() and str(path) == name == name.strip(), "root")
    require(
        all(part != ".." and ":" not in part and len(part) < 256 for part in path.parts), "parts"
    )
    forbidden = {"response", "responses", "res", "res_audio", "answer", "answers", "response_audio"}
    require(not any(part.casefold() in forbidden for part in path.parts[:-1]), "role")
    require(path.suffix.lower() == ".wav", "format")
    return name


def requested_media(train, held):
    answers = {
        r.answer_path.casefold()
        for groups in (train, held)
        for rows in groups.values()
        for r in rows
    }
    wanted = {}
    for rows in held.values():
        for row in rows:
            try:
                name = media_path(row.question_path)
            except ValueError:
                continue
            if name.casefold() not in answers:
                wanted[name] = key_for(name)
    require(len(wanted) == len(set(wanted.values())), "key_collision")
    return wanted


def geometry(meta):
    return (
        isinstance(meta, dict)
        and set(meta) == {"sha256", "rate", "channels", "width", "frames"}
        and all(type(meta[k]) is int for k in ("frames", "rate", "channels", "width"))
        and isinstance(meta["sha256"], str)
        and re.fullmatch("[a-f0-9]{64}", meta["sha256"])
        and 0 < meta["frames"] <= 2**22
        and (meta["rate"], meta["channels"], meta["width"]) == (16000, 1, 2)
    )


def inspect(train, held, prior, current, earlier=()):
    require(
        {r.question_path for rows in train.values() for r in rows} == prior.keys(),
        "reference_members",
    )
    require(all(geometry(m) for m in prior.values()), "reference_format")
    require(all(re.fullmatch("[a-f0-9]{64}", h) for h in earlier), "reference_sha")
    hashes = {m["sha256"] for m in prior.values()} | set(earlier)
    roots, _, reasons = examine(held, train)
    wanted = requested_media(train, held)
    seen = Counter(m["sha256"] for m in current.values() if geometry(m))
    linked = defaultdict(set)
    for group, rows in held.items():
        require(len(rows) in (1, 2, 3) and all(r.group == group for r in rows), "group_identity")
        flags = reasons[group]
        if len({canonical(row.reply) for row in rows}) != len(rows):
            flags.add("repeated_candidate")
        for row in rows:
            if row.question_path not in wanted:
                flags.add("ambiguous_or_unsafe_path")
                continue
            meta = current.get(row.question_path)
            if meta is None:
                flags.add("missing")
                continue
            if not geometry(meta):
                flags.add("geometry")
                continue
            if meta["frames"] < 1280:
                flags.add("no_tick")
            digest = meta["sha256"]
            if digest == sha(bytes(meta["frames"] * 2)):
                flags.add("silent")
            if digest in hashes:
                flags.add("prior_pcm")
            if seen[digest] > 1:
                flags.add("repeated_pcm")
        linked[roots[group]].update(flags)
    blocked = {k: sorted(linked[v]) for k, v in roots.items()}
    counts = {}
    for arity in (1, 2, 3):
        keys = [k for k, v in held.items() if len(v) == arity]
        weights = Counter(roots[k] for k in keys if not blocked[k])
        counted = Counter(reason for k in keys for reason in blocked[k])
        counts[str(arity)] = {
            "total": len(keys),
            "kept": weights.total(),
            "components": len(weights),
            "excluded": len(keys) - weights.total(),
            "reasons": dict(sorted(counted.items())),
            "effective": effective_size(list(weights.values())),
        }
    return Audit(roots, blocked, counts)


def query_order(key):
    return sha(b"styletalk_query_v1\0" + key.encode())


def handout(held, current, audit):
    issued = set()

    def issue():
        value = secrets.token_hex(32)
        require(value not in issued and re.fullmatch("[a-f0-9]{64}", value), "token_collision")
        issued.add(value)
        return value

    require(audit.roots.keys() == audit.blocked.keys() == held.keys(), "incomplete_audit")
    components = {k: issue() for k in sorted(set(audit.roots.values()))}
    requests = []
    by_key = {}
    private = []
    for group, rows in held.items():
        opaque = issue()
        options = sorted([canonical(row.reply) for row in rows], key=lambda x: sha(x.encode()))
        blocked = audit.blocked[group]
        entries = []
        for row in rows:
            key = issue()
            entries.append(
                {
                    "key": key,
                    "source": key_for(row.question_path),
                    "answer": sha(canonical(row.reply).encode()),
                }
            )
            if blocked:
                continue
            require(geometry(current[row.question_path]), "missing_signal")
            requests.append(
                {
                    "key": key,
                    "group": opaque,
                    "history": canonical(row.history),
                    "current": canonical(row.current),
                    "options": options,
                }
            )
            by_key[key] = current[row.question_path]
        private.append(
            {
                "group": opaque,
                "component": components[audit.roots[group]],
                "members": sorted(entries, key=lambda m: m["key"]),
                "reasons": blocked,
            }
        )
    requests.sort(key=lambda x: query_order(x["key"]))
    private.sort(key=lambda x: x["group"])
    roster = {k: by_key[k] for k in sorted(by_key)}
    require(
        len(roster) == len(requests) == sum(int(k) * v["kept"] for k, v in audit.counts.items()),
        "lost_inputs",
    )
    return Handoff(requests, roster, private)

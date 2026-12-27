from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations

from reasoning_direct_store import digest, implementation, protocol, rank, read, require, save

NAMES = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand million".split()
)


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def grams(tokens, size):
    return set(zip(*(tokens[i:] for i in range(size))))


def features(text):
    tokens = tuple(words(text))
    require(tokens, "Missing question")
    masked = tuple("#" if t.isdecimal() or t in NAMES else t for t in tokens)
    return tokens, grams(tokens, 3), grams(masked, 2)


def similar(a, b, pct):
    shared = len(a & b)
    return bool(shared) and 100 * shared >= pct * (len(a) + len(b) - shared)


def project(rows, audio_paths):
    paths = Counter(r["audio_path"] for r in rows)
    output = []
    for index, row in enumerate(rows):
        path = row["audio_path"]
        reader, source, text = row["reader"], row["source_id"], row["question"]
        require(
            all(type(v) in (int, str) and str(v).strip() for v in (reader, source))
            and isinstance(text, str) and words(text),
            "Missing source, speaker or question",
        )
        duplicate = paths[path] != 1
        key = rank("duplicate", str(index)) if duplicate else rank("clip", path)
        output.append({
            "id": key, "path": path, "reader": rank("reader", str(reader)),
            "source": rank("source", str(source)), "question": text,
            "path_ok": not duplicate and path in audio_paths,
        })
    require(len({r["id"] for r in output}) == len(rows), "Clip ID collision")
    return sorted(output, key=lambda row: row["id"])


def review_packet(rows):
    return {r["id"][:12]: r["question"] for r in rows}


def audit_edges(packet, audit):
    require(
        set(audit) == {"packet_sha256", "reviewed", "merge", "uncertain"}
        and audit["packet_sha256"] == digest(packet) and audit["reviewed"] == len(packet)
        and isinstance(audit["merge"], list) and isinstance(audit["uncertain"], list),
        "Incomplete independent question review",
    )
    edges = set()
    for group in audit["merge"]:
        require(
            isinstance(group, list) and len(group) >= 2 and len(set(group)) == len(group)
            and set(group) <= set(packet),
            "Unknown or duplicate paraphrase identifier",
        )
        edges.update(combinations(sorted(group), 2))
    unresolved = set(audit["uncertain"])
    require(unresolved <= set(packet), "Unknown unresolved family")
    return edges, unresolved


def families(rows, audit):
    packet = review_packet(rows)
    require(len(packet) == len(rows), "Ambiguous local audit IDs")
    manual, unresolved = audit_edges(packet, audit)
    parent = {r["id"]: r["id"] for r in rows}
    vectors = {r["id"]: features(r["question"]) for r in rows}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = []
    for a, b in combinations(sorted(rows, key=lambda r: r["id"]), 2):
        i, j = a["id"], b["id"]
        left, right = vectors[i], vectors[j]
        reasons = []
        if a["source"] == b["source"]:
            reasons.append("source")
        if left[0] == right[0]:
            reasons.append("exact")
        if similar(left[1], right[1], 55):
            reasons.append("trigrams")
        if similar(left[2], right[2], 60):
            reasons.append("masked")
        if (i[:12], j[:12]) in manual:
            reasons.append("audit")
        if reasons:
            edges.append([i, j, reasons])
            parent[root(i)] = root(j)

    groups = defaultdict(list)
    for row in rows:
        groups[root(row["id"])].append(row)
    return list(groups.values()), edges, unresolved


def allocate(rows, audit, spec):
    groups, edges, unresolved = families(rows, audit)
    edge_digest = digest(edges)
    readers = sorted({row["reader"] for row in rows})
    folds = dict(zip(readers, spec["reader_rank_folds"], strict=True))
    selected = Counter()
    records = []
    for members in sorted(groups, key=lambda group: min(r["id"] for r in group)):
        ids = sorted(r["id"] for r in members)
        family = digest(ids)
        all_folds = {folds[r["reader"]] for r in members}
        uncertain = any(i[:12] in unresolved for i in ids)
        valid = [r["id"] for r in members if r["path_ok"]]
        for r in members:
            i, reader = r["id"], r["reader"]
            fold = folds[reader]
            if not r["path_ok"]:
                reason = "path"
            elif len(all_folds) != 1:
                reason = "cross_fold"
            elif uncertain:
                reason = "uncertain"
            elif i != min(valid):
                reason = "same_family"
            elif fold == "reserve":
                reason = "reserve"
            else:
                reason = ""
            records.append({"id": i, "reader": reader, "fold": fold, "family": family, "exclude": reason})

    records.sort(key=lambda r: r["id"])
    for r in records:
        if r["exclude"]:
            continue
        reader = r["reader"]
        if selected[reader] >= spec["take_per_reader"][r["fold"]]:
            r["exclude"] = "extra"
        else:
            r["position"] = selected[reader]
            selected[reader] += 1
    chosen = [r for r in records if not r["exclude"]]
    require(len(chosen) == len({r["family"] for r in chosen}), "Repeated selected family")
    summary = {
        "review_sha256": digest(audit), "edges_sha256": edge_digest,
        "edges": len(edges), "edge_criteria": Counter(k for _, _, why in edges for k in why),
        "families": len(groups), "records": len(records), "reviewed": audit["reviewed"],
        "excluded": Counter(r["exclude"] for r in records if r["exclude"]),
        "selected": Counter(r["fold"] for r in chosen),
        "per_reader_in_rank_order": [selected[r] for r in readers],
    }
    return records, edges, summary


def run(study):
    rows = study.load("questions", ())
    audit = read(study.local("audit"))
    records, edges, summary = allocate(rows, audit, protocol()["sampling"])
    save(study.local("edges"), edges)
    study.seal("groups", records, summary | {"code": implementation("groups")}, ("questions",))
    print(summary)

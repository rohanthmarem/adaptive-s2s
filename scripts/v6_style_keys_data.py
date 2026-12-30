from __future__ import annotations

import csv
import io
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from scripts import reasoning_styletalk_release as release
from scripts.reasoning_direct_store import ROOT, digest, parse, require, sha
from scripts.reasoning_styletalk import canonical, read_pinned
from scripts.reasoning_styletalk_audio import key_for
from scripts.reasoning_styletalk_cache import layout
from scripts.reasoning_styletalk_model import AXES, NAMES, TAGGED, Words, turns, utterance
from scripts.reasoning_styletalk_pilot import pilot_keys


WIDTH = 1 + 14 + 320 + 320 + 84
POOLED = slice(15, 655)
SURFACE = slice(655, WIDTH)


@dataclass(frozen=True)
class Queries:
    ids: tuple[str, ...]
    words: tuple[Words, ...]
    audio: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        n = len(self.ids)
        require(n and all(self.ids) and len(set(self.ids)) == len(self.words) == n, "query_identity")
        require(self.valid.shape == (n,) and self.valid.dtype == np.bool_, "query_mask")
        require(self.audio.shape == (n, WIDTH) and self.audio.dtype == np.float64
                and np.isfinite(self.audio).all(), "audio_layout")
        require(not self.audio[~self.valid].any(), "missing_audio")
        for w in self.words:
            require(w.history and w.current and not TAGGED.search(w.history)
                    and not TAGGED.search(w.current), "query_markup")
            *history, last = turns(w)
            require(history and all(role in ("H", "A", "B") for role, _ in history)
                    and last == ("C", w.current), "turn_roles")


def verify_targets(queries, roots, replies, styles):
    n = len(queries.ids)
    require(len(replies) == n and all(r and not TAGGED.search(r) for r in replies), "reply_markup")
    require(styles.shape == (n, 3) and styles.dtype.kind in "iu", "style_shape")
    for col, axis in zip(styles.T, AXES, strict=True):
        require(((0 <= col) & (col < len(axis))).all(), "style_range")
    require(len(roots) == n and all(roots), "component_count")


@dataclass(frozen=True)
class Training:
    queries: Queries
    roots: tuple[str, ...]
    replies: tuple[str, ...]
    styles: np.ndarray

    def __post_init__(self):
        require(self.queries.valid.all(), "training_coverage")
        verify_targets(self.queries, self.roots, self.replies, self.styles)


@dataclass(frozen=True)
class Answers:
    ids: tuple[str, ...]
    roots: tuple[str, ...]
    pairs: np.ndarray
    replies: tuple[str, ...]
    styles: np.ndarray
    prior_overlap: np.ndarray
    expanded_overlap: np.ndarray
    pilot: np.ndarray

    def check(self, queries):
        verify_targets(queries, self.roots, self.replies, self.styles)
        require(self.ids == queries.ids, "answer_alignment")
        n = len(queries.ids)
        require(self.pairs.shape == (n // 2, 2) and self.pairs.dtype.kind in "iu"
                and np.array_equal(np.sort(self.pairs.ravel()), np.arange(n)), "pair_partition")
        for left, right in self.pairs:
            require(queries.words[left] == queries.words[right] and self.roots[left] == self.roots[right]
                    and queries.valid[left] == queries.valid[right], "inconsistent_dyad")
        for mask in (self.pilot, self.prior_overlap, self.expanded_overlap):
            require(mask.shape == (n // 2,) and mask.dtype == np.bool_, "sensitivity_shape")
        require(not (self.prior_overlap & ~self.expanded_overlap).any(), "lost_ancestry")


def cache(records, arrays, spec):
    keys, repeated, short = layout(records)
    assets = spec["assets"]
    require(len(records) == spec["split"]["raw_rows"] and not short
            and len(repeated) == spec["split"]["repeated_rows"], "wave_counts")
    require(len(keys) == spec["split"]["unique_pcm_cached"]
            and assets["ordered_keys"] == digest(keys), "acoustic_order")
    require(all(re.fullmatch("[a-f0-9]{64}", row["sha256"]) for row in records.values()), "wave_digest")
    require(set(arrays) == {"keys", "tails", "ticks", *assets["widths"]}, "acoustic_fields")
    require(arrays["keys"].dtype == "S64"
            and np.array_equal(arrays["keys"], np.asarray(keys, dtype="S64")), "acoustic_keys")
    ticks, tails = np.divmod([records[k]["frames"] for k in keys], 1280)
    require(int(ticks.sum()) == assets["ticks"] and int(tails.sum()) == assets["tail_samples"]
            and np.array_equal(arrays["ticks"], ticks) and np.array_equal(arrays["tails"], tails), "clock")
    for field, width in assets["widths"].items():
        x = arrays[field]
        require(x.shape == (len(keys), width) and x.dtype.kind in "iuf" and np.isfinite(x).all(), "cache_block")
    contour = arrays["contour"]
    require(np.array_equal(arrays["timing"][:, 0], ticks)
            and np.array_equal(arrays["pitch_level_clock"], contour[:, :9])
            and np.array_equal(contour[:, 0], ticks)
            and np.allclose(contour[:, -1], np.log(ticks), atol=1e-10, rtol=0), "contour_clock")
    values = np.column_stack((np.log(ticks), contour[:, 1:-1], arrays["pooled"], arrays["causal42"]))
    require(values.shape == (len(keys), WIDTH), "acoustic_width")
    return dict(zip(keys, values, strict=True))


def styles_for(payload, wanted):
    result = {}
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader)
    current = header.index("curr_audio_id")
    columns = tuple(header.index("curr_" + name) for name in NAMES)
    for row in reader:
        key = key_for(row[current])
        if key in wanted:
            require(key not in result, "repeated_tag_key")
            require(all(row[i] in axis for i, axis in zip(columns, AXES, strict=True)), "unknown_tag")
            result[key] = tuple(axis.index(row[i]) for i, axis in zip(columns, AXES, strict=True))
    require(result.keys() == wanted, "target_coverage")
    return result


def words(row):
    history = canonical(TAGGED.sub(r"\1: ", row.history))
    return Words(history, canonical(utterance(row.current)))


def links(row, records, bank):
    key = key_for(row.question_path)
    context = words(row)
    history = " ".join(x for _, x in list(turns(context))[:-1])
    for text in (history, context.current, utterance(row.reply)):
        if text:
            yield "words", release.lexical_key(text)
    yield "pcm", records[key]["sha256"]
    if key in bank:
        for name, indices in (("pooled", POOLED), ("surface", SURFACE)):
            vector = np.asarray(bank[key][indices], dtype="<f8")
            yield name, sha(np.where(vector == 0, 0.0, vector).tobytes())


def components(groups, records, bank):
    old, _, reasons = release.examine(groups)
    parent = dict(old)

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    initial = defaultdict(set)
    for group, rows in groups.items():
        initial[old[group]].update(reasons[group])
        if any(key_for(row.question_path) not in bank for row in rows):
            initial[old[group]].add("unavailable")
    original = {k for k in groups if not initial[old[k]]}
    owners, collisions = {}, Counter()
    for group, rows in sorted(groups.items()):
        for row in rows:
            for item in links(row, records, bank):
                first = owners.setdefault(item, group)
                a, b = root(first), root(group)
                if a != b:
                    parent[max(a, b)] = min(a, b)
                if item[0] != "words":
                    collisions[item] += 1
    roots = {g: root(g) for g in groups}
    blocks = defaultdict(set)
    for group in groups:
        blocks[roots[group]].update(initial[old[group]])
    for mark, count in collisions.items():
        if count > 1:
            blocks[roots[owners[mark]]].add("duplicate_" + mark[0])
    return old, original, roots, blocks


def split(payload, records, bank, pilot, *, reveal=False):
    groups, _ = release.parse_rows(payload)
    require(all(len(rows) in (1, 2) for rows in groups.values()), "group_sizes")
    rows = {key_for(r.question_path): r for batch in groups.values() for r in batch}
    require(len(rows) == sum(map(len, groups.values())) and rows.keys() == records.keys()
            and set(bank) <= set(rows) and set(pilot) <= set(bank), "manifest_alignment")
    old, original, roots, blocked = components(groups, records, bank)
    singles = {g for g, batch in groups.items() if len(batch) == 1}
    pairs = sorted(set(groups) - singles, key=lambda g: digest(["P80_dyad", g]))
    require(all(words(groups[g][0]) == words(groups[g][1]) for g in pairs), "paired_text")
    excluded = {roots[g] for g in pairs}
    old_singles = {old[g] for g in singles}
    expanded_singles = {roots[g] for g in singles}
    pilot_roots = {roots[rows[k].group] for k in pilot}
    train = {k for k, r in rows.items() if roots[r.group] not in excluded and not blocked[roots[r.group]]}
    held = {k for k, r in rows.items() if r.group not in singles}
    require(train and held and all(rows[k].group in singles for k in train)
            and not ({roots[rows[k].group] for k in train} & excluded), "crossing_root")
    require(not ({mark for k in train for mark in links(rows[k], records, bank)}
                 & {mark for k in held for mark in links(rows[k], records, bank)}), "crossing_link")

    def order(keys):
        return sorted(keys, key=lambda key: digest(["P80_row", key]))

    def packet(keys):
        ids = tuple(digest(["P80_input", k]) for k in keys)
        keep = np.array([not blocked[roots[rows[k].group]] for k in keys], dtype=bool)
        matrix = np.zeros((len(keys), WIDTH), np.float64)
        for i, key in enumerate(keys):
            if keep[i]:
                matrix[i] = bank[key]
        return Queries(ids, tuple(words(rows[k]) for k in keys), matrix, keep)

    def targets(keys):
        labels = styles_for(payload, set(keys))
        identifiers = tuple(digest(["P80_component", roots[rows[k].group]]) for k in keys)
        replies = tuple(canonical(utterance(rows[k].reply)) for k in keys)
        return identifiers, replies, np.array([labels[k] for k in keys], np.int64)

    train_keys, blind_keys = order(train), order(held)
    training = Training(packet(train_keys), *targets(train_keys))
    blind = packet(blind_keys)
    prior = np.array([old[g] in old_singles for g in pairs], bool)
    expanded = np.array([roots[g] in expanded_singles for g in pairs], bool)
    touched = np.array([roots[g] in pilot_roots for g in pairs], bool)
    counts = {
        "singleton_rows": len(singles), "training_rows": len(train), "training_components": len(set(training.roots)),
        "dyads": len(pairs), "dyad_components": len(excluded), "usable_dyads": int(blind.valid.sum()) // 2,
        "old_retained": sum(len(groups[g]) for g in original),
        "old_blocked_dyads": sum(g not in original for g in pairs),
        "prior_overlap": int(prior.sum()), "expanded_overlap": int(expanded.sum()),
        "pilot_rows": len(pilot), "pilot_components": len(pilot_roots),
        "pilot_direct_dyad_rows": len(held.intersection(pilot)), "pilot_training_rows": len(train.intersection(pilot)),
        "pilot_components_touched_dyads": int(touched.sum()),
        "singleton_rows_purged_for_dyads": sum(roots[g] in excluded for g in singles),
        "blocked_by_reason": dict(Counter(reason for g in groups for reason in blocked[roots[g]])),
        "crossings": 0,
    }
    answers = None
    if reveal:
        indexes = {key: i for i, key in enumerate(blind_keys)}
        paired = np.array([[indexes[k] for k in order(key_for(r.question_path) for r in groups[g])]
                           for g in pairs], np.int64)
        identifiers, replies, styles = targets(blind_keys)
        answers = Answers(blind.ids, identifiers, paired, replies, styles, prior, expanded, touched)
        answers.check(blind)
    return training, blind, counts, answers


def prepare(spec, *, reveal=False):
    assets = spec["assets"]
    payload = release.training_bytes({"train_sha256": assets["csv"]})
    records = parse(read_pinned(ROOT / assets["manifest"], 2 ** 22, assets["manifest_sha256"]))
    encoded = read_pinned(ROOT / assets["bank"], assets["bytes"], assets["sha256"])
    require(len(encoded) == assets["bytes"], "cache_size")
    with np.load(io.BytesIO(encoded), allow_pickle=False) as source:
        require(len(source.files) == len(set(source.files)), "repeated_cache_field")
        bank = cache(records, dict(source), spec)
    pilot = pilot_keys(records)
    require(digest(pilot) == assets["pilot_digest"], "pilot_order")
    result = split(payload, records, bank, pilot, reveal=reveal)
    counts, expected = result[2], spec["split"]
    require(counts["singleton_rows"] == expected["groups"]["singletons"]
            and counts["dyads"] == expected["groups"]["dyads"] == expected["denominator"]
            and counts["old_retained"] == expected["old_retained"]
            and counts["old_blocked_dyads"] == expected["old_blocked_dyads"], "original_cohort")
    return result

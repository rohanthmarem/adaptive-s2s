from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from contextlib import contextmanager
from itertools import islice

from . import footer
from .common import (
    SOURCE, WORK, Rejected, check_id, checkpoint, load, offline, rank, require, seal, sha, show, write_once,
)
from .pcm import MAX_AUDIO_BYTES, inventory, wav_info
from .riff import Summary
from .transfer import ARCHIVE, RESERVE, SOURCE_LOCK, WAVE_BUDGET, available


INDEX = WORK / "inventory.json"
PREPARED = WORK / "prepared.json"
RUBRICS = WORK / "criteria.json"
FIRST, LAST = SOURCE["user_turns"]


def fields(summary):
    result = {}
    for name in summary["columns"]:
        top = name.split(".")[0]
        normalized = top.lower()
        require(result.setdefault(normalized, top) == top, "ambiguous_columns")
    return result


def identify(names, *keys):
    present = [names[k] for k in keys if k in names]
    require(len(present) == 1, "missing_or_ambiguous_field")
    return present[0]


def turns(names, speaker, kind):
    last = LAST if speaker == "user" else LAST - 1
    return [identify(names, f"{speaker}_turn_{i}_{kind}") for i in range(1, last + 1)]


def axis(value):
    require(isinstance(value, str), "axis_type")
    return re.sub(r"[\s_-]+", " ", value.strip().casefold())


def select(items, count=SOURCE["rows"], targets=SOURCE["target_rows"]):
    seen, rows = set(), []
    for group, offset, identifier, label in items:
        require(type(identifier) in (int, str) and str(identifier).strip(), "identifier")
        key = rank("task", identifier)
        require(key not in seen, "duplicate_task")
        seen.add(key)
        if axis(label) == axis(SOURCE["axis"]):
            rows.append([group, offset, key])
    require(len(seen) == count and len(rows) == targets, "cohort_changed")
    return rows


def projection_cost(summary, selected):
    names = fields(summary)
    groups = {group for group, _, _ in selected}
    ids = [identify(names, "id", "task_id"), identify(names, "axis")]
    text = turns(names, "user", "transcript") + turns(names, "assistant", "transcript")
    audio = turns(names, "user", "audio")
    blobs = {column + ".bytes": summary["columns"][column + ".bytes"] for column in audio}
    bounds = footer.projection({**summary, "columns": blobs}, audio, groups)
    bounds["uncompressed_bytes"] = sum(summary["groups"][g]["chunks"][c["index"]][2]
                                       for g in groups for c in blobs.values())
    return {"index": footer.projection(summary, ids, range(len(summary["groups"]))),
            "text": footer.projection(summary, text, groups),
            "audio_upper": bounds,
            "criteria": footer.projection(summary, [identify(names, "rubric", "rubrics")], groups)}


def identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def verified_archive(path, summary):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == SOURCE["bytes"], "source_size")
    before = identity(path.stat())
    require(checkpoint(path) == SOURCE["sha256"], "source_digest")
    with path.open("rb") as stream:
        require(identity(os.fstat(stream.fileno())) == before, "source_replaced")
        stream.seek(-summary["footer_bytes"], 2)
        tail = stream.read(summary["footer_bytes"])
        require(sha(tail) == summary["footer_sha256"], "source_footer")
        stream.seek(0)
        with pq.ParquetFile(stream, **footer.parquet_options()) as archive:
            require(footer.summarize(archive.metadata, tail) == summary, "metadata_drift")
            yield archive
    require(identity(path.stat()) == before, "source_replaced")


def batches(archive, group, columns):
    expected = {column.split(".")[0] for column in columns}
    count = 0
    for batch in archive.iter_batches(batch_size=1, columns=columns, row_groups=[group], use_threads=False):
        require(batch.num_rows == 1 and set(batch.schema.names) == expected, "projection_failed")
        yield count, batch
        count += 1
    require(count == archive.metadata.row_group(group).num_rows, "incomplete_group")


def census(archive, summary):
    names = fields(summary)
    key, category = identify(names, "id", "task_id"), identify(names, "axis")
    return select((group, i, b[key][0].as_py(), b[category][0].as_py())
                  for group in range(len(summary["groups"]))
                  for i, b in batches(archive, group, [key, category]))


def selected_groups(index):
    groups = defaultdict(dict)
    for group, offset, key in index:
        require(offset not in groups[group], "duplicate_offset")
        groups[group][offset] = check_id(key)
    return groups


def checked_text(value):
    require(value is None or type(value) is str, "invalid_text")
    text = (value or "").strip()
    require(len(text) <= 65536 and "\x00" not in text, "text_bounds")
    return text


def history(users, assistant, *, release=False):
    users = [checked_text(text) for text in users]
    while users and not users[-1]:
        users.pop()
    require(FIRST <= len(users) <= LAST and all(users), "missing_user_turn")
    raw = list(islice(assistant, len(users) - 1))
    prior = [checked_text(text) for text in raw]
    if release and len(raw) == len(users) - 1 and raw[-1] is None and all(prior[:-1]):
        return {"reference": users, "prior": [*prior[:-1], None], "absent_prior": len(raw)}
    require(len(prior) == len(users) - 1 and all(prior), "incomplete_assistant_history")
    return {"reference": users, "prior": prior}


def history_counts(records):
    counts = {"complete": 0, "sparse": 0, "null_prior": 0, "released_prior": 0, "user_turns": 0}
    for task in records.values():
        users, prior = task["reference"], task["prior"]
        require(FIRST <= len(users) <= LAST and len(users) == len(prior) + 1
                and len(task["audio"]) == len(users), "history_length")
        sparse = "absent_prior" in task
        if sparse:
            require(type(task["absent_prior"]) is int and task["absent_prior"] == len(prior)
                    and prior[-1] is None, "sparse_offset")
        released = prior[:-1] if sparse else prior
        require(all(checked_text(t) for t in users + released), "unreleased_text")
        counts["sparse" if sparse else "complete"] += 1
        counts["user_turns"] += len(users)
        counts["null_prior"] += prior.count(None)
        counts["released_prior"] += len(released)
    require(counts["user_turns"] == len(records) + counts["null_prior"] + counts["released_prior"],
            "history_denominators")
    return counts


def audio_path(digest):
    path = WORK / "waves" / (check_id(digest) + ".wav")
    require(path.resolve() == WORK.resolve() / "waves" / path.name, "wave_path")
    return path


def embedded(scalar):
    import pyarrow as pa

    if scalar.is_valid and pa.types.is_struct(scalar.type):
        require([field.name for field in scalar.type] == ["bytes"], "unrequested_audio_path")
        scalar = scalar["bytes"]
    require(scalar.is_valid and (pa.types.is_binary(scalar.type) or pa.types.is_large_binary(scalar.type)),
            "expected_embedded_audio")
    buffer = scalar.as_buffer()
    require(0 < buffer.size <= MAX_AUDIO_BYTES, "audio_limit")
    return buffer.to_pybytes()


def prepare(archive, summary, index, expected, presence=None):
    from .presence import last_user, state, summarize

    names = fields(summary)
    user = turns(names, "user", "transcript")
    prior = turns(names, "assistant", "transcript")
    audio = turns(names, "user", "audio")
    records, written, slots = {}, set(), set()
    observed = Summary()
    positions = []
    stored = 0
    for group, offsets in selected_groups(index).items():
        for i, batch in batches(archive, group, user + prior):
            if i in offsets:
                values = [batch[c][0].as_py() for c in user]
                users = [state(value) for value in values]
                answers = [batch[c][0].as_py() for c in prior[:max(0, last_user(users) - 1)]]
                positions.append((users, [state(value) for value in answers]))
                record = history(values, answers, release=presence is not None)
                records[offsets[i]] = {**record, "audio": []}
        for turn, column in enumerate(audio):
            for i, batch in batches(archive, group, [column + ".bytes"]):
                if i not in offsets:
                    continue
                key = offsets[i]
                require((key, turn) not in slots, "duplicate_slot")
                slots.add((key, turn))
                row = batch[column][0]
                require([field.name for field in row.type] == ["bytes"], "unrequested_audio_path")
                present = row.is_valid and row["bytes"].is_valid
                task = records[key]
                require(present == (turn < len(task["reference"])), "audio_turn_mismatch")
                if not present:
                    observed.add(None)
                    continue
                require(len(task["audio"]) == turn, "turn_order")
                data = embedded(row)
                info = wav_info(data)
                observed.add(memoryview(data))
                digest = info["sha256"]
                if digest not in written:
                    stored += len(data)
                    require(stored <= WAVE_BUDGET, "wave_budget")
                    available(WORK, RESERVE + len(data))
                    destination = audio_path(digest)
                    write_once(destination, data)
                    require(checkpoint(destination) == digest, "wave_write_mismatch")
                    written.add(digest)
                task["audio"].append(info)
                del data
    require(len(slots) == len(index) * len(audio), "slot_coverage")
    require(len(records) == len(index) and all(len(r["audio"]) == len(r["reference"]) for r in records.values()),
            "missing_turn_audio")
    actual = {"tasks": len(records), "slots": len(slots), **observed.report()}
    require(actual == expected, "layout_drift")
    if presence is not None:
        require(summarize(positions) == presence, "presence_drift")
        require(sum("absent_prior" in task for task in records.values()) == 1, "unexpected_gap_count")
    return records, stored


def criteria(raw):
    if isinstance(raw, str):
        raw = json.loads(raw)
    require(isinstance(raw, list) and 0 < len(raw) <= 128, "rubric_structure")
    values = [checked_text(s) for s in raw]
    require(all(values), "empty_criterion")
    return values


def read_criteria(archive, summary, index):
    column = identify(fields(summary), "rubric", "rubrics")
    records = {}
    for group, offsets in selected_groups(index).items():
        for i, batch in batches(archive, group, [column]):
            if i in offsets:
                records[offsets[i]] = criteria(batch[column][0].as_py())
    require(len(records) == len(index), "incomplete_criteria")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("census", "prepare", "criteria"))
    parser.add_argument("--source-pin", required=True)
    parser.add_argument("--footer-pin", required=True)
    parser.add_argument("--index-pin")
    parser.add_argument("--generation-pin")
    parser.add_argument("--bounds-pin")
    parser.add_argument("--presence-pin")
    args = parser.parse_args()
    offline()
    source = load(SOURCE_LOCK, "source", check_id(args.source_pin))
    require(source["bytes"] == SOURCE["bytes"] and source["sha256"] == SOURCE["sha256"]
            and source["footer"] == args.footer_pin, "source_binding")
    summary = load(WORK / "footer.json", "footer", check_id(args.footer_pin))
    if args.stage != "census":
        index = load(INDEX, "index", check_id(args.index_pin))
        require(index["footer"] == args.footer_pin and index["source"] == args.source_pin, "wrong_footer")
    if args.stage == "prepare":
        presence = None
        if args.presence_pin:
            presence = load(WORK / "presence.json", "presence", check_id(args.presence_pin))
            require(presence.pop("index") == args.index_pin, "presence_binding")
        expected = load(WORK / "riff.json", "bounds", check_id(args.bounds_pin))
        require(expected.pop("index") == args.index_pin and len(index["rows"]) == SOURCE["target_rows"],
                "bounds_binding")
    if args.stage == "criteria":
        from .generation import frozen

        frozen(check_id(args.generation_pin), args.index_pin)
    with verified_archive(ARCHIVE, summary) as archive:
        if args.stage == "census":
            selected = census(archive, summary)
            costs = projection_cost(summary, selected)
            record = {"source": args.source_pin, "footer": args.footer_pin, "rows": selected, "estimates": costs}
            report = {"tasks": len(selected), "estimates": costs}
            path, kind = INDEX, "index"
        elif args.stage == "prepare":
            records, stored = prepare(archive, summary, index["rows"], expected, presence)
            record = {"index": args.index_pin, "bounds": args.bounds_pin, "tasks": records}
            report = {"tasks": len(records), "stored": stored, "slots": expected["slots"], **inventory(records)}
            if presence is not None:
                record["presence"] = args.presence_pin
                counts = history_counts(records)
                require(counts == {"complete": 116, "sparse": 1, "user_turns": 600,
                                   "released_prior": 482, "null_prior": 1}, "history_drift")
                report.update(counts)
            path, kind = PREPARED, "prepared"
        else:
            records = read_criteria(archive, summary, index["rows"])
            record = {"generation": args.generation_pin, "tasks": records}
            report = {"tasks": len(records), "criteria": sum(map(len, records.values()))}
            path, kind = RUBRICS, "criteria"
    show({"pin": seal(path, kind, record), **report})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        show({"rejected": str(error) if isinstance(error, Rejected) else type(error).__name__})
        raise SystemExit(1) from None

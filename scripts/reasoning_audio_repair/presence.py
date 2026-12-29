from __future__ import annotations

import argparse
from collections import Counter

from .archive import FIRST, INDEX, LAST, batches, checked_text, fields, selected_groups, turns, verified_archive
from .common import SOURCE, WORK, Rejected, check_id, load, offline, require, seal, show
from .transfer import ARCHIVE, SOURCE_LOCK


STATES = ("null", "empty", "whitespace", "nonempty")
TASKS = (
    "total", "complete", "user_gap", "user_outside_range", "missing_prior", "missing_immediate",
    "missing_earlier", "all_prior_missing", "multiple_missing", "consecutive_missing",
    "prior_null", "prior_empty", "prior_whitespace",
)


def state(value):
    if value is None:
        return "null"
    if checked_text(value):
        return "nonempty"
    return "whitespace" if value else "empty"


def last_user(slots):
    return max((i for i, tag in enumerate(slots, start=1) if tag == "nonempty"), default=0)


def summarize(rows):
    tasks = Counter(dict.fromkeys(TASKS, 0))
    counts = {key: Counter(dict.fromkeys(STATES, 0)) for key in ("user", "prior", "immediate", "earlier")}
    for users, prior in rows:
        end = last_user(users)
        require(len(users) == LAST and len(prior) == max(0, end - 1)
                and set(users + prior) <= set(STATES), "invalid_slots")
        valid = FIRST <= end <= LAST
        gap = any(slot != "nonempty" for slot in users[:end])
        skipped = [tag != "nonempty" for tag in prior]
        tasks["total"] += 1
        tasks["user_gap"] += int(gap)
        tasks["user_outside_range"] += int(not valid)
        tasks["missing_prior"] += int(any(skipped))
        tasks["missing_earlier"] += int(any(skipped[:-1]))
        tasks["missing_immediate"] += int(any(skipped[-1:]))
        tasks["multiple_missing"] += int(sum(skipped) > 1)
        tasks["consecutive_missing"] += int(any(a and b for a, b in zip(skipped, skipped[1:])))
        tasks["all_prior_missing"] += int(bool(prior) and all(skipped))
        tasks["complete"] += int(valid and not gap and not any(skipped))
        for tag in STATES[:-1]:
            tasks["prior_" + tag] += int(tag in prior)
        counts["user"].update(users)
        counts["prior"].update(prior)
        counts["immediate"].update(prior[-1:])
        counts["earlier"].update(prior[:-1])
    return {"tasks": dict(tasks), **{k: dict(v) for k, v in counts.items()}}


def positions(archive, summary, index):
    names = fields(summary)
    users = turns(names, "user", "transcript")
    prior = turns(names, "assistant", "transcript")
    for group, offsets in selected_groups(index).items():
        seen = {}
        for offset, batch in batches(archive, group, users):
            if offset in offsets:
                require(offset not in seen, "duplicate_user_row")
                seen[offset] = [state(batch[name][0].as_py()) for name in users]
        require(set(seen) == set(offsets), "missing_user_row")
        ends = {i: last_user(slots) for i, slots in seen.items()}
        previous = {i: [] for i in offsets}
        for turn, name in enumerate(prior, start=1):
            needed = {i for i, end in ends.items() if turn < end}
            if not needed:
                break
            for offset, batch in batches(archive, group, [name]):
                if offset in needed:
                    require(len(previous[offset]) == turn - 1, "assistant_slot_order")
                    previous[offset].append(state(batch[name][0].as_py()))
        for i in offsets:
            yield seen[i], previous[i]


def validate(report):
    require(set(report) == {"tasks", "user", "prior", "earlier", "immediate"}, "presence_groups")
    for name, counts in report.items():
        require(set(counts) == set(TASKS if name == "tasks" else STATES)
                and all(type(n) is int and n >= 0 for n in counts.values()), "presence_fields")
    n = report["tasks"]["total"]
    require(n == SOURCE["target_rows"] and sum(report["user"].values()) == LAST * n
            and sum(report["immediate"].values()) <= n and sum(report["prior"].values()) <= (LAST - 1) * n
            and all(report["prior"][tag] == report["earlier"][tag] + report["immediate"][tag] for tag in STATES)
            and all(value <= n for value in report["tasks"].values()), "presence_coverage")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--footer-pin", required=True)
    parser.add_argument("--source-pin", required=True)
    parser.add_argument("--index-pin", required=True)
    args = parser.parse_args()
    offline()
    summary = load(WORK / "footer.json", "footer", check_id(args.footer_pin))
    source = load(SOURCE_LOCK, "source", check_id(args.source_pin))
    index = load(INDEX, "index", check_id(args.index_pin))
    require(source["bytes"] == SOURCE["bytes"] and source["sha256"] == SOURCE["sha256"]
            and source["footer"] == args.footer_pin == index["footer"] and index["source"] == args.source_pin
            and len(index["rows"]) == SOURCE["target_rows"], "binding")
    with verified_archive(ARCHIVE, summary) as archive:
        result = summarize(positions(archive, summary, index["rows"]))
    validate(result)
    key = seal(WORK / "presence.json", "presence", {"index": args.index_pin, **result})
    show({"pin": key, **result})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        show({"rejected": str(error) if isinstance(error, Rejected) else type(error).__name__})
        raise SystemExit(1) from None

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

SOUNDS = {"um", "uh", "erm", "er", "mm", "hmm", "uh-huh", "mm-hmm"}


def uninterrupted(events):
    current = []
    end = -1.0
    for row in events:
        if current and row[0] - end >= 0.32:
            yield current
            current = []
        current.append(row)
        end = max(end, row[1])
    if current:
        yield current


def windows(events, allow_cuts):
    for turn in uninterrupted(events):
        if not allow_cuts:
            yield turn, 0.16, 0.16
            continue
        end = -1
        edges = []
        for index, row in enumerate(turn):
            if row[0] >= end - 1e-7:
                edges.append(index)
            end = max(end, row[1])
        edges.append(len(turn))
        for k, i in enumerate(edges[:-1]):
            for n in range(k + 1, len(edges)):
                j = edges[n]
                if turn[j - 1][0] - turn[i][0] > 8:
                    break
                if j - i >= 6:
                    yield (
                        turn[i:j],
                        0.16 if i == 0 else 0,
                        0.16 if j == len(turn) else 0,
                    )


def candidates(events, allow_cuts=False):
    for group, left_pad, right_pad in windows(events, allow_cuts):
        start, stop = group[0][0], max(row[1] for row in group)
        speaker = group[0][3]
        if start < 0.16 or not 2.6 <= stop - start <= 8.0 or len(group) < 6:
            continue
        if not all(row[2] == "word" and row[3] == speaker for row in group):
            continue
        hits = [i for i, row in enumerate(group) if row[4] in SOUNDS]
        filler = None
        if hits:
            if len(hits) != 1 or not 2 <= hits[0] < len(group) - 2:
                continue
            a, b, _, _, word = group[hits[0]]
            if (
                word not in ("um", "uh", "erm", "er")
                or b - a < 0.32
                or a - start < 0.64
                or stop - b < 0.64
            ):
                continue
            filler = [a, b]
        yield {
            "speaker": speaker,
            "start": start,
            "end": stop,
            "filler": filler,
            "words": len(group),
            "left_pad": left_pad,
            "right_pad": right_pad,
        }


def select(events, *, allow_cuts=False):
    pool = list(candidates(events, allow_cuts))
    pool.sort(key=lambda c: -(c["right_pad"] + c["left_pad"]))
    plain = [c for c in pool if c["filler"] is None]
    output = []

    def length(row):
        return round(row["end"] - row["start"], 3)

    for row in pool:
        if row["filler"] is None:
            continue
        same = [
            r
            for r in plain
            if r["speaker"] == row["speaker"]
            and abs(length(r) - length(row)) <= 1
            and abs(r["words"] - row["words"]) <= 4
        ]
        if same:
            matched = min(
                same,
                key=lambda r: (
                    -r["left_pad"] - r["right_pad"],
                    abs(length(row) - length(r)),
                    abs(row["words"] - r["words"]),
                    r["start"],
                ),
            )
            plain.remove(matched)
            output.append((row, matched))
            if allow_cuts:
                break
    return output


def tally(clips, runs):
    refs = {row["id"]: row["filler"] for row in clips}
    if (
        len(refs) != len(clips)
        or len(refs) != len(runs)
        or not refs
        or {run["id"] for run in runs} != set(refs)
        or len({r["arm"] for r in runs}) != 1
    ):
        raise ValueError("Expected a complete replay for exactly one arm")
    targets = sum(ref is not None for ref in refs.values())
    hit = ordinary = count = 0
    for run in runs:
        bounds = refs[run["id"]]
        times = run["delivered_ms"]
        if bounds is not None:
            hit += any(bounds[0] <= t < bounds[1] for t in times)
        else:
            ordinary += bool(times)
        count += len(times)
    return {
        "targets": targets,
        "detected": hit,
        "ordinary": len(refs) - targets,
        "ordinary_fires": ordinary,
        "extra_alerts": count - hit,
        "event_cues": sum(r["event_cues"] for r in runs),
        "event_prompts": sum(r["event_prompts"] for r in runs),
    }


def panel():
    from prepare_conversation import ANNOTATIONS, BASE, DIGEST
    from v6_boundaries import fingerprint, intervals
    from v6_spans import checked_entries

    path = BASE / ANNOTATIONS
    if fingerprint(path) != DIGEST:
        raise ValueError("Invalid AMI manual archive")
    meetings = [
        r
        for r in checked_entries()
        if r["source"] == "ami_scenario" and r["split"] == "validation"
    ]
    teams = {}
    with ZipFile(path) as archive:
        for allow_cuts in (False, True):
            for row in sorted(meetings, key=lambda m: m["meeting"]):
                if row["team"] in teams:
                    continue
                events = intervals(archive, row, Counter())
                selected = select(events, allow_cuts=allow_cuts)
                if selected:
                    teams[row["team"]] = (row, selected[0])
    if len(teams) != len({m["team"] for m in meetings}):
        raise ValueError("Missing matched examples from a validation group")
    return list(teams.values())


def materialize(root):
    import soundfile as sf
    from v6_boundaries import fingerprint
    from v6_conversations import file_for

    folder = root / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for n, (meeting, pair) in enumerate(panel()):
        for which, record in enumerate(pair if n % 2 == 0 else pair[::-1]):
            start = round((record["start"] - record["left_pad"]) * 16000)
            end = round((record["end"] + record["right_pad"]) * 16000)
            if not 0 <= start < end <= meeting["samples"]:
                raise ValueError("Missing source context")
            data, rate = sf.read(
                file_for(meeting),
                start=start,
                stop=end,
                dtype="float32",
                always_2d=True,
            )
            if rate != 16000 or len(data) != end - start:
                raise ValueError("Mismatched sample clock")
            name = f"pause_{n:02d}_{which}"
            path = folder / f"{name}.wav"
            sf.write(path, data.mean(1), rate, subtype="FLOAT")
            times = record["filler"]
            items.append(
                {
                    "sentence_code": name,
                    "id": name,
                    "corpus": "ami_scenario",
                    "rank_probe": "filled_pause",
                    "meeting": meeting["meeting"],
                    "team": meeting["team"],
                    "speaker": record["speaker"],
                    "start_sample": start,
                    "end_sample": end,
                    "trimmed": not (record["left_pad"] and record["right_pad"]),
                    "filler": [round(t * 1000 - start / 16) for t in times]
                    if times
                    else None,
                    "path": str(path),
                    "sha256": fingerprint(path),
                }
            )
    (folder / "panel.json").write_text(json.dumps(items, indent=2) + "\n")
    return items


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(len(materialize(args.out)))

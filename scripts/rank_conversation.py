import argparse
import base64
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

AXES = ("hesitation", "urgency")


def clips(events):
    for i, (start, end, kind, speaker, word) in enumerate(events):
        if kind == "laugh" or (i and start - events[i - 1][1] < 0.15):
            continue
        if any(t[1] > start - 0.1 for t in events[:i] if t[3] != speaker):
            continue
        for j in range(i + 1, min(i + 36, len(events))):
            a, b, tag, who, _ = events[j]
            if who != speaker or tag == "laugh" or a - end > 1.1:
                break
            end = max(end, b)
            if end - start > 6:
                break
            if (
                end - start >= 2.0
                and j - i >= 3
                and (j + 1 == len(events) or events[j + 1][0] - end >= 0.15)
            ):
                yield speaker, (round(start - 0.08, 3), round(end + 0.08, 3))
                break


def sample(root, rng):
    pool = defaultdict(list)
    meetings = json.loads((root / "manifest.json").read_text())
    protected = {
        s for m in meetings if m["split"] != "train" for s in m["speakers"].values()
    }
    for m in meetings:
        if m["split"] != "train":
            continue
        name = m["meeting"]
        events = list(
            map(json.loads, (root / f"{name}.jsonl").read_text().splitlines())
        )
        for speaker, span in clips(events):
            if (
                speaker not in protected
                and speaker in m["speakers"].values()
                and span[0] >= 0
            ):
                pool[name, speaker].append(span)
    pairs = []
    keys = list(pool)
    used = defaultdict(list)
    while len(pairs) < 120:
        before = len(pairs)
        rng.shuffle(keys)
        for name, speaker in keys:
            choices = [
                s
                for s in pool[name, speaker]
                if all(s[1] <= a or s[0] >= b for a, b in used[name])
            ]
            rng.shuffle(choices)
            for a in choices:
                b = next(
                    (
                        s
                        for s in choices
                        if abs(s[0] - a[0]) > 10
                        and 0.8 < (s[1] - s[0]) / (a[1] - a[0]) < 1.25
                    ),
                    None,
                )
                if b:
                    pairs.append(dict(meeting=name, speaker=speaker, spans=[a, b]))
                    used[name].extend((a, b))
                    break
            if len(pairs) == 120:
                break
        if len(pairs) == before:
            raise ValueError(f"Only {before} pairs")
    rng.shuffle(pairs)
    return pairs


def audio(root, pair):
    sounds = []
    with sf.SoundFile(root / "audio" / f"{pair['meeting']}.Mix-Headset.wav") as f:
        for start, end in pair["spans"]:
            f.seek(round(start * f.samplerate))
            x = f.read(round((end - start) * f.samplerate), dtype="float32")
            if np.sqrt(np.mean(x * x)) < 0.0001:
                raise ValueError(pair)
            x *= min(0.92 / np.abs(x).max(), 0.06 / np.sqrt(np.mean(x * x)))
            buf = io.BytesIO()
            sf.write(buf, x, f.samplerate, format="WAV", subtype="PCM_16")
            sounds.append(base64.b64encode(buf.getvalue()).decode())
    return sounds


def assignments(rng):
    tasks = {}
    for axis in AXES:
        for batch in range(6):
            ids = list(range(20 * batch, 20 * batch + 20))
            flips = {i: rng.randrange(2) for i in ids}
            for rater in range(5):
                rng.shuffle(ids)
                rows = [(i, (flips[i] + rater) % 2) for i in ids]
                for i, flip in rng.sample(rows[:10], 2):
                    rows.insert(rng.randint(16, len(rows)), (i, 1 - flip))
                tasks[f"{axis}-{batch + 1}-{rater + 1}"] = rows
    return tasks


def build(root, out):
    rng = random.Random(42)
    pairs = sample(root, rng)
    sounds = [audio(root, p) for p in pairs]
    tasks = assignments(rng)
    key = hashlib.sha256(json.dumps([pairs, tasks, sounds]).encode()).hexdigest()[:16]
    out.mkdir(parents=True, exist_ok=True)
    (out / "key.json").write_text(
        json.dumps(dict(key=key, pairs=pairs, tasks=tasks), indent=2)
    )
    template = Path(__file__).with_suffix(".html").read_text()
    for task, rows in tasks.items():
        data = dict(
            key=key,
            task=task,
            clips=[[sounds[i][f], sounds[i][1 - f]] for i, f in rows],
        )
        (out / f"{task}.html").write_text(
            template.replace("TASK_DATA", json.dumps(data))
        )
    print(
        len(pairs),
        len({p["speaker"] for p in pairs}),
        len({p["meeting"] for p in pairs}),
        len(tasks),
    )


def aggregate(manifest, submissions):
    votes = defaultdict(Counter)
    quality = {}
    for result in submissions:
        task = result["task"]
        rows = manifest["tasks"][task]
        answers = result["answers"]
        if (
            result["key"] != manifest["key"]
            or task in quality
            or len(answers) != len(rows)
        ):
            raise ValueError(task)
        first = {}
        repeats = []
        for (i, flip), value in zip(rows, answers, strict=True):
            if value not in ("A", "B", "tie", "unclear"):
                raise ValueError(value)
            answer = (
                ("B" if value == "A" else "A")
                if flip and value in ("A", "B")
                else value
            )
            if i in first:
                repeats.append(answer == first[i])
            else:
                first[i] = answer
        flagged = sum(repeats) < 2 or max(
            Counter(answers)[v] for v in ("A", "B")
        ) > 0.75 * len(rows)
        quality[task] = dict(matches=sum(repeats), flagged=flagged)
        if not flagged:
            for i, v in first.items():
                votes[task.split("-")[0], i][v] += 1
    labels = []
    for (axis, i), counts in sorted(votes.items()):
        winner, n = counts.most_common(1)[0]
        labels.append(
            dict(
                axis=axis,
                pair=i,
                votes=dict(counts),
                winner=winner
                if counts.total() == 5 and n >= 4 and winner in ("A", "B")
                else None,
            )
        )
    return dict(quality=quality, labels=labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/conversation"))
    p.add_argument("--out", type=Path, default=Path("out/rank_pilot"))
    p.add_argument("--responses", type=Path)
    args = p.parse_args()
    if args.responses is None:
        build(args.root, args.out)
    else:
        paths = list(args.responses.glob("*.json"))
        if not paths:
            p.error("No responses")
        report = aggregate(
            json.loads((args.out / "key.json").read_text()),
            [json.loads(f.read_text()) for f in paths],
        )
        (args.out / "labels.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

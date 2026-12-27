from functools import lru_cache

import numpy as np

from policy_iud import read
from policy_iud.alignment import edit_boundaries, recognize, reference, split_edits
from policy_iud.blocks import collect, completed, read_block
from policy_iud.capture import segment
from policy_iud.options import CHOICES, REQUESTS, checked
from policy_iud.protocol import CLOCK, CONDITIONS, GAMMA, PROFILE
from policy_iud.reference import ALIGNMENTS


def normalize(values):
    return values / max(np.abs(values).sum(), 1e-6)


def masks(entry, *, use_text):
    if use_text:
        boundary = np.asarray(edit_boundaries(entry), dtype=float)
        goal = np.r_[0., boundary[:-1]]
    else:
        first, second = [np.asarray(row["roles"]) for row in entry["options"]]
        goal, parent = (first - second).T
        goal = np.sign(goal).astype(float)
        boundary = np.r_[goal[1:], 0.] - parent
        if not goal.any():
            goal = np.r_[0., boundary[:-1]]
    boundary[-1] = 0.
    if len(boundary) > 2:
        boundary[:-1] -= boundary[:-1].mean()
        goal[1:] -= goal[1:].mean()
    return np.vstack([normalize(goal), normalize(boundary)])


def entity_ranges(entry, selected):
    result = []
    for first, last in entry["entities"]:
        indices = [i for i in selected.mapping[first:last] if i is not None]
        result.append((min(indices), max(indices)) if indices else None)
    return result


def overlap(times, n, step):
    start = step * np.arange(n)
    left, right = np.array(times, dtype=float).T
    mass = np.maximum(0., np.minimum(start + step, right[:, None]) - np.maximum(start, left[:, None]))
    return mass / np.maximum(1e-8, mass.sum(1, keepdims=True))


def windows(times, n, step):
    ranges = (
        times + [(max(a, b - .16), b) for a, b in times]
        + [(b, b + .16) if b > a else (0., 0.) for a, b in times]
    )
    return np.split(overlap(ranges, n, step), 3)


def summaries(states, geometry):
    x = states.astype(float, copy=False)
    over, end, after = geometry
    mean = over @ x
    std = np.sqrt(np.maximum(0., over @ (x * x) - mean * mean))
    centered = x - x.mean(axis=0)
    return np.column_stack([over @ centered, std, end @ centered, after @ centered])


def word_scores(head, hidden, selected):
    rows = [
        {"text": token, "start": a, "end": b}
        for token, (a, b) in zip(selected.tokens, selected.spans, strict=True)
    ]
    trace = {"delay_ms": head.lag * 80, "audio_ms": len(hidden) * 80, "words": rows}
    head.attach(trace, hidden)
    return np.array([r.get("focus_id", 0) for r in rows], dtype=float) / 255.


def clocks(selected, observed, focus):
    info, times, emphasis, gaps = [], [], [], []
    spans = selected.spans
    for interval in observed:
        if interval is None:
            times.append((0., 0.))
            info.append([0.] * 10)
            emphasis.append([0.] * 4)
            gaps.append(0.)
            continue
        i, j = interval
        a, b = spans[i][0], spans[j][1]
        length = b - a
        width = sum(map(len, selected.tokens[i:j + 1]))
        left = a - spans[i - 1][1] if i else 0.
        right = spans[j + 1][0] - b if j + 1 < len(spans) else 0.
        following = spans[j + 1][1] - b if j + 1 < len(spans) else 0.
        speed = length / width
        last = b - spans[j][0]
        info.append([
            length, np.log1p(50 * length), speed, np.log1p(50 * speed),
            left, right, np.log1p(50 * max(0., right)), right + last, right + speed,
            following,
        ])
        current = focus[i:j + 1]
        emphasis.append([current.mean(), current.max(), current[-1], focus[j + 1] if j + 1 < len(focus) else 0.])
        times.append((a, b))
        gaps.append(right)
    return np.asarray(info), np.asarray(emphasis), times, np.asarray(gaps)


def project(entry, selected, states, duration, head, role, text):
    observed = entity_ranges(entry, selected)
    focus = word_scores(head, states["gamma"], selected)
    timing, scores, times, gaps = clocks(selected, observed, focus)
    n = len(states["gamma"])
    tick = windows(times, n, .08)
    frames = windows(times, 4 * n, .02)
    front = summaries(states["front"], frames)
    hand = front.reshape(len(times), 4, -1)[:, :, 32:].reshape(len(times), -1)
    blocks = {
        "timing": timing, "focus": scores, "hand": hand, "front": front,
        "lexical": np.asarray(split_edits(entry, selected.tokens), dtype=float),
    }
    for name in ("guided", "v5", "gamma"):
        blocks[name] = summaries(states[name], tick)
    result = {key: (role @ x).ravel() for key, x in blocks.items()}
    for name in ("hand", "guided", "timing"):
        result["edit_time" if name == "timing" else "edit_" + name] = (text @ blocks[name]).ravel()
    position = np.arange(len(times))
    curve = np.array([1., np.log(duration), duration])
    result["length"] = np.outer(role @ position, curve).ravel()
    result["frozen_focus_score"] = float(role[0] @ scores[:, 0])
    result["pause_after_argument"] = float(role[1] @ gaps)
    return result


def encode(batch, get):
    rows, base = [], None
    for selected, states, duration in batch:
        result = get(selected, states, duration) if selected.valid else None
        if result is not None and base is None:
            base = {name: np.zeros_like(x) for name, x in result.items()}
        rows.append(result)
    if base is None:
        return {}
    arrays = {name: np.array([(r or base)[name] for r in rows], dtype="<f4") for name in base}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Non-finite acoustic contrast")
    return arrays


def columns(table, get):
    arrays = {}
    aligned = {condition: encode(records, get) for condition, records in table.items()}
    template = next((rows for rows in aligned.values() if rows), None)
    if template is None:
        raise ValueError("No reference features")
    for condition, records in table.items():
        prefix = condition + "__"
        arrays[prefix + "keys"] = np.asarray([s.key for s, _, _ in records])
        arrays[prefix + "status"] = np.asarray([s.status for s, _, _ in records])
        items = aligned[condition] or {name: np.zeros_like(x) for name, x in template.items()}
        arrays.update({prefix + name: values for name, values in items.items()})
    return arrays


def compare(cue, catalog, states, length, transcript, common, author):
    def align(tokens):
        return cue.timing.align(states["gamma"], tokens, length)

    observed = recognize(transcript, catalog, align)
    tokens = catalog[common]["words"]
    breaks = np.linspace(0., length, len(tokens) + 1)
    uniform = list(zip(breaks[:-1], breaks[1:], strict=True))
    return {
        "shared": reference(common, catalog, align(tokens)),
        "recognized": observed,
        "uniform": reference(common, catalog, uniform),
        "producer": reference(common, catalog, author),
    }


def stream(i, batch):
    arrays = {}
    with read_block("v5", i, batch) as source:
        ticks, digests, samples = source["ticks"], source["digest"], source["samples"]
        arrays["front"] = segment(source["front"], ticks, 4)
        arrays["v5"] = segment(source["hidden"], ticks)
    for stage in ("guided", "gamma"):
        with read_block(stage, i, batch) as source:
            if not np.array_equal(source["ticks"], ticks):
                raise ValueError("Encoder clocks differ")
            arrays[stage] = segment(source["hidden"], ticks)
    with read_block("asr", i, batch) as source:
        if not np.array_equal(source["digest"], digests):
            raise ValueError("ASR recorded different audio")
        heard = source["text"]
    if len(samples) != len(batch) or len(heard) != len(batch) or not np.array_equal(samples // 1280, ticks):
        raise ValueError("Incorrect duration or transcript count")
    for j, record in enumerate(batch):
        yield record["id"], {k: x[j] for k, x in arrays.items()}, samples[j] / 16000., str(heard[j])


def extract():
    from adaptive_s2s.focus_cue import FocusCue

    for stage in ("v5", "guided", "gamma", "asr"):
        completed(stage)
    cue = FocusCue.load(PROFILE, GAMMA, CLOCK)
    catalog, common = checked(CHOICES), checked(REQUESTS)
    author = read(ALIGNMENTS)

    @lru_cache(maxsize=None)
    def basis(key):
        return [masks(catalog[key], use_text=t) for t in (False, True)]

    def features(selected, states, length):
        return project(catalog[selected.key], selected, states, length, cue.head, *basis(selected.key))

    def compute(i, batch):
        table = {name: [] for name in CONDITIONS}
        for key, states, length, text in stream(i, batch):
            selections = compare(cue, catalog, states, length, text, common[key], author[key])
            for name in CONDITIONS:
                table[name].append((selections[name], states, length))
        return columns(table, features)

    collect("features", compute)

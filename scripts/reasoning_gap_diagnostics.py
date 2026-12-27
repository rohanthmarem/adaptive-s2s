import json
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from reasoning_gap_data import (
    CLOCK,
    EXPERIMENT,
    checked,
    require,
)
from reasoning_gap_match import BASELINE, COSTS, matched
from reasoning_gap_model import WEIGHTS, blocks, choose, predict
from reasoning_gap_reference import HANDOVER, SIDE, SUPPORT
from reasoning_gap_replay import measure, schedule
from reasoning_gap_score import PRIMARY, Group, delta, panel

PROTOCOL = EXPERIMENT / "gap_secondary_plan.json"
PROTOCOL_SHA = "0d9b3779d40f0791c6b7894677603b19bf8df38e81de4e10207960df58c46c2f"
checked(PROTOCOL, PROTOCOL_SHA)
PLAN = json.loads(PROTOCOL.read_bytes())
CAPS = np.array([PLAN["secondary"]["dev_caps"][key] for key in (*COSTS, "idle_ms")])
TRANSFER = ("small", "small_cue", "gamma_int8", "gamma_int8_cue")
RATES = (
    "sent",
    "speech",
    "hold",
    "hold_same_act",
    "backchannel",
    "unsupported",
    "duplicate",
    "edge",
    "handover_near",
    "incoming",
    "renewal",
    "renewal_censored",
)
COLUMNS = (*COSTS, "idle_ms", *(k + "_per_hour" for k in RATES))


def pack(value, widths):
    require(
        value.ndim == 2
        and value.shape[0] == sum(widths) + 1
        and np.isfinite(value).all(),
        "Invalid weight block",
    )
    parts = [value[-1].astype("<f4").tobytes()]
    for matrix in np.split(value[:-1], np.cumsum(widths)[:-1]):
        scale = (np.max(np.abs(matrix), axis=0) / 127).astype("<f4")
        scale[scale == 0] = 1
        code = np.rint(matrix / scale).clip(-127, 127).astype(np.int8)
        parts.extend((scale.tobytes(), code.tobytes()))
    return b"".join(parts)


def unpack(data, widths, outputs):
    require(
        len(data) == outputs * (4 + sum(widths) + 4 * len(widths)),
        "Invalid packed size",
    )
    bias = np.frombuffer(data, "<f4", outputs)
    offset = bias.nbytes
    blocks = []
    for width in widths:
        scale = np.frombuffer(data, "<f4", outputs, offset)
        offset += scale.nbytes
        code = np.frombuffer(data, np.int8, width * outputs, offset)
        offset += code.nbytes
        blocks.append(code.reshape(width, outputs) * scale)
    return np.vstack((*blocks, bias))


def compact(models):
    packed = {}
    sizes = {}
    for name, widths in PLAN["quantization"]["blocks"].items():
        value = models[name]
        encoded = pack(value, widths)
        packed[name] = unpack(encoded, widths, value.shape[1])
        sizes[name] = {
            "original": value.nbytes,
            "expanded": packed[name].nbytes,
            "packed": len(encoded),
            "sha256": sha256(encoded).hexdigest(),
        }
    return packed, sizes


def packed_choices(values, weights, prices):
    result = {}
    for source in ("small", "gamma_int8"):
        cue = predict((values[source],), weights["cue"])
        for suffix in ("", "_cue"):
            arm = source + suffix
            y = predict(blocks(values, arm, cue), weights["small" + suffix])
            result["packed_" + arm] = choose(y, prices)
    return result


def indices(selected):
    item = [selected[PRIMARY][k] for k in COSTS]
    require(
        all(k == PRIMARY and 0 <= i < len(WEIGHTS) for k, i in item),
        "No transferable primary prices",
    )
    return [i for _, i in item]


def constrain(costs):
    np.testing.assert_allclose(costs["fixed"][BASELINE], CAPS, atol=1e-8, rtol=0)
    result = {}
    for arm, curve in costs.items():
        if arm == "fixed":
            continue
        result[arm] = {}
        for k, name in enumerate(COSTS):
            candidates = [(CAPS[k], CAPS[1 - k], len(curve))]
            for i, pair in enumerate(curve):
                if pair[1 - k] <= CAPS[1 - k] and pair[2] <= CAPS[2]:
                    candidates.append((pair[k], pair[1 - k], i))
            best = min(candidates)
            result[arm][name] = (
                [arm, best[-1]]
                if best[-1] < len(curve) and best[0] < CAPS[k]
                else ["fixed", BASELINE]
            )
    return result


def outcomes(ref, stops, limits, waits, frames):
    when = schedule(stops, limits, waits)
    sent = when >= 0
    index, gap = ref.gaps.lookup(when)
    start, end = ref.gaps.start[index], ref.gaps.end[index]
    handover = ref.role[index] == HANDOVER
    near = gap & handover & (end - when <= SIDE)
    supported = np.abs(stops[:, None] * CLOCK - start) <= SUPPORT
    incoming = (
        supported
        & handover
        & (end <= when)
        & (when < end + SIDE)
        & ref.speech.lookup(when)[1]
    )
    following = stops[:, None] + limits[:, None] + 1
    require((following <= frames + 1).all(), "VAD limit exceeds session")
    soon = following <= stops[:, None] + waits + 10
    renewal = sent & soon & (following <= frames)
    censored = sent & soon & (following > frames)
    return {
        key: mask.sum(axis=0)
        for key, mask in {
            "handover_near": near,
            "incoming": incoming,
            "renewal": renewal,
            "renewal_censored": censored,
        }.items()
    }


class Tracked(Group):
    def add(self, row, ref, stops, limits, predictions):
        super().add(row, ref, stops, limits, predictions)
        for arm, waits in predictions.items():
            for key, values in outcomes(ref, stops, limits, waits, row.count).items():
                self.scores[arm][key] = values + self.scores[arm].get(key, 0)

    def quantized(self, row, ref, stops, limits, original, compressed, columns):
        for arm in TRANSFER:
            key = "packed_" + arm
            baseline, waits = original[arm][:, columns], compressed[key]
            source = original[arm.replace("gamma_int8", "small")][:, columns]
            source_time = schedule(stops, limits, source)
            base_time = schedule(stops, limits, baseline)
            when = schedule(stops, limits, waits)
            for metric, values in {
                "vs_small_decisions": (baseline != source).sum(0),
                "vs_small_emissions": (base_time != source_time).sum(0),
            }.items():
                series = self.scores[arm].setdefault(
                    metric, np.zeros(len(WEIGHTS), np.int64)
                )
                series[columns] += values
            score = measure(ref, stops, limits, waits)
            score.update(
                vs_small_decisions=(source != waits).sum(0),
                vs_small_emissions=(source_time != when).sum(0),
                decisions_changed=(baseline != waits).sum(0),
                emissions_changed=(base_time != when).sum(0),
                cancelled_instead=((base_time >= 0) & (when < 0)).sum(0),
                released_instead=((base_time < 0) & (when >= 0)).sum(0),
            )
            group = self.scores.setdefault(key, {})
            for metric, values in score.items():
                group[metric] = values + group.get(metric, 0)


def three(teams, arm):
    return np.stack(
        [np.column_stack((g.curve(arm), g.curve(arm, "idle")[:, 1])) for g in teams]
    )


def rates(teams, selected):
    summary, points = {}, {}
    for arm in ("fixed", *selected):
        count = np.stack(
            [np.column_stack([g.scores[arm][k] for k in RATES]) for g in teams]
        )
        hours = np.array([g.time / 3_600_000_000 for g in teams])
        rates = count / hours[:, None, None]
        summary[arm] = np.round(
            np.concatenate((three(teams, arm), rates), axis=2).mean(0), 8
        ).tolist()
        points[arm] = count.sum(0).tolist()
    return {
        "units": COLUMNS,
        "counts": RATES,
        "team_mean": summary,
        "pooled_counts": points,
    }


def transfer(teams, columns):
    out = {}
    for arm in TRANSFER:
        base = arm.replace("gamma_int8", "small")
        for label in (arm, "packed_" + arm):
            packed = label != arm
            result = {}
            for column, k in enumerate(COSTS):
                idx = columns[column]
                j = column if packed else idx
                counts = sum((Counter(g.point(label, j)) for g in teams), Counter())
                actual = three(teams, label)[:, j]
                result[k] = {
                    "macro": actual.mean(0).tolist(),
                    "vs_small_same_cue": delta(actual, three(teams, base)[:, idx]),
                    "counts": dict(counts),
                }
                if packed:
                    result[k]["vs_unpacked"] = delta(actual, three(teams, arm)[:, idx])
            out[label] = result
    return out


def compare(primary, secondary, first, second):
    channels = ("primary", "secondary")
    controls = (primary, secondary)
    result = {
        name: rates(teams, choice)
        for name, teams, choice in zip(channels, controls, (first, second), strict=True)
    }
    fixed = three(primary, "fixed")[:, BASELINE]
    original = panel(primary)
    detail = defaultdict(dict)
    for k in COSTS:
        key, i = first[PRIMARY][k]
        arm, j = second[PRIMARY][k]
        before = three(primary, key)[:, i]
        after = three(secondary, arm)[:, j]
        detail[k] = {
            "vs_primary": delta(after, before),
            "vs_fixed608": delta(after, fixed),
            "above_held_fixed608": (after.mean(0) > fixed.mean(0)).tolist(),
            "matched_vs_original": {
                name: matched(after[:, :2], curve, k)
                for name, curve in original.items()
            },
        }
    return result | {
        "secondary_comparisons": detail,
        "quantization": transfer(primary, indices(first)),
    }

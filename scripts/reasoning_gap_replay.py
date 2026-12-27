import numpy as np
from reasoning_gap_data import ACTIONS, CLOCK, HORIZON, PLAN, TICK, require
from reasoning_gap_reference import (
    BACKCHANNEL,
    HANDOVER,
    HOLD_LIMIT,
    RESUME,
    SUPPORT,
    strata,
)


def schedule(stops, limits, waits):
    require(
        stops.ndim == 1
        and limits.shape == stops.shape
        and waits.ndim == 2
        and waits.shape[0] == len(stops)
        and np.isin(waits, ACTIONS).all()
        and (limits >= ACTIONS[0]).all()
        and np.all(stops[:-1] + limits[:-1] < stops[1:]),
        "Incompatible trigger and wait matrices",
    )
    return np.where(waits <= limits[:, None], (stops[:, None] + waits) * CLOCK, -1)


def repeated(index, within):
    ids = np.where(within, index, -1)
    seen = np.maximum.accumulate(ids, axis=0)
    result = np.zeros_like(within)
    result[1:] = within[1:] & (ids[1:] == seen[:-1])
    return result


def observations(ref, stops, limits, waits):
    when = schedule(stops, limits, waits)
    sent = when >= 0
    index, gap = ref.gaps.lookup(when)
    start, end = ref.gaps.start[index], ref.gaps.end[index]
    role = ref.role[index]
    repeat = repeated(index, gap)
    support = np.abs(start - stops[:, None] * CLOCK) <= SUPPORT
    first = gap & ~repeat
    valid = first & support
    resume = gap & (role == RESUME)
    hold = resume & (end - start <= HOLD_LIMIT)
    danger = sent & (~valid | hold)
    handover = role == HANDOVER
    delay = when - start
    gain = np.where(valid & handover, np.maximum(0, HORIZON - delay), 0)
    return {
        "when": when,
        "sent": sent,
        "index": index,
        "gap": gap,
        "support": support,
        "repeat": repeat,
        "valid": valid,
        "resume": resume,
        "hold": hold,
        "handover": handover,
        "delay": delay,
        "duration": end - start,
        "danger": danger,
        "gain": gain,
    }


def targets(ref, stops, limits):
    waits = np.broadcast_to(np.asarray(ACTIONS), (len(stops), len(ACTIONS)))
    observed = observations(ref, stops, limits, waits)
    return np.column_stack((observed["danger"], observed["gain"] / HORIZON))


def gap_coverage(ref, stops, limits):
    waits = np.broadcast_to(np.asarray(ACTIONS), (len(stops), len(ACTIONS)))
    observed = observations(ref, stops, limits, waits)
    start = observed["gap"][:, 0]
    anchored = observed["support"] & observed["gap"]
    surfaces = {
        "trigger": observed["index"][start, 0],
        "supported": observed["index"][anchored[:, 0], 0],
        "reachable": observed["index"][anchored],
    }
    counts = {
        key: np.bincount(ids, minlength=len(ref.role)) for key, ids in surfaces.items()
    }
    duration = ref.gaps.end - ref.gaps.start
    bins = PLAN["reference"]["bins_ms"]
    ranges = {
        f"from_{a}_ms": (duration >= a * 1000) & (duration < b * 1000)
        for a, b in zip(bins, bins[1:] + [10_000_000], strict=True)
    }
    masks = strata(ref)
    cuts = {**masks, **ranges}
    for key in ("hold", "handover", "backchannel"):
        cuts.update(
            {f"{key}_{name}": masks[key] & mask for name, mask in ranges.items()}
        )
    result = {}
    for key, mask in cuts.items():
        result[key] = {
            "gaps": int(mask.sum()),
            **{
                name: int((mask & (values > 0)).sum())
                for name, values in counts.items()
            },
            "no_trigger": int((mask & (counts["trigger"] == 0)).sum()),
            "not_reachable": int((mask & (counts["reachable"] == 0)).sum()),
            "multiple_triggers": int((mask & (counts["trigger"] > 1)).sum()),
        }
    return result


def measure(ref, stops, limits, waits):
    observed = observations(ref, stops, limits, waits)
    sent, gap, duplicate, valid, hold, risk = (
        observed[k] for k in ("sent", "gap", "repeat", "valid", "hold", "danger")
    )
    when, index, duration, delay = (
        observed[k] for k in ("when", "index", "duration", "delay")
    )
    speech = ref.speech.lookup(when)[1]
    vocal = ref.vocal.lookup(when)[1]
    idle = valid & (duration >= HORIZON)
    resume = observed["resume"]
    unsupported = gap & ~observed["support"]
    handover = observed["handover"]
    hit = handover & valid
    inside = (delay >= 80_000) & (duration - delay > 80_000)
    onset_clear = duration - delay > 160_000
    backchannel = gap & (ref.role[index] == BACKCHANNEL)
    same_act = hold & ref.same_act[index]
    raw_credit = np.where(
        gap & ~duplicate & handover, np.maximum(0, HORIZON - delay), 0
    )
    indicators = {
        "sent": sent,
        "speech": speech,
        "edge": sent & ~(gap | speech),
        "unsupported": unsupported,
        "duplicate": duplicate,
        "all_gap": gap,
        "supported_first": valid,
        "hold": hold,
        "hold_same_act": same_act,
        "hold_after_filler": hold & ref.previous_filler[index],
        "backchannel": backchannel,
        "all_resume": resume,
        "handover": gap & handover,
        "handover_hits": hit,
        "handover_on_time": hit & (delay < HORIZON),
        "idle_hits": idle,
        "vocal": vocal,
        "harm": risk,
        "harm_interrupt": speech | hold,
        "harm_same_act": (sent & ~valid) | same_act,
        "harm_resume800": (sent & ~valid) | (resume & (duration <= 800_000)),
        "harm_resume1600": (sent & ~valid) | (resume & (duration <= HORIZON)),
        "harm_bc": risk | backchannel,
        "harm_vocal": risk | vocal,
        "harm_no_support_test": (sent & ~gap) | hold | duplicate,
        "harm_interior": risk | (sent & ~inside),
        "harm_near_onset": risk | (sent & ~onset_clear),
    }
    counts = {name: mask.sum(axis=0) for name, mask in indicators.items()}
    gain = observed["gain"]
    sums = {
        "gain_us": gain,
        "gain_preoffset_us": gain
        * (stops[:, None] * CLOCK // TICK * TICK <= ref.gaps.start[index]),
        "gain_sustained_us": gain * ref.sustained[index],
        "gain_interior_us": gain * inside,
        "gain_no_support_test_us": raw_credit,
        "gain_near_onset_us": gain * onset_clear,
        "hit_delay_us": hit * delay,
        "idle_gain_us": np.where(idle, np.maximum(0, HORIZON - delay), 0),
    }
    counts.update({name: values.sum(axis=0) for name, values in sums.items()})
    require(
        np.array_equal(
            counts["sent"], counts["all_gap"] + counts["speech"] + counts["edge"]
        ),
        "Unaccounted emission",
    )
    require(
        np.all(counts["handover_hits"] <= (ref.role == HANDOVER).sum()),
        "Repeated handover credit",
    )
    return counts

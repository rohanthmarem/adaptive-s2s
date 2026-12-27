import copy

import pytest

from scripts import v6_path_charts as charts


def binding():
    def group(n):
        row = {
            "pairs": n,
            "native_individual": n * 2,
            "both_orders_correct": 1,
            "free_both_orders_correct": 1,
            "free_both_orders_swapped": 0,
            "ordered": 0.5,
            "free_letter_count_by_order": [2 * n, 2 * n],
        }
        return {v: {arm: copy.deepcopy(row) for arm in charts.BINDING} for v in charts.TEMPLATES}

    sides = {s: group(241) for s in ("FEMALE", "MALE")}
    combined = group(482)
    for models in combined.values():
        for item in models.values():
            item.update(both_orders_correct=2, free_both_orders_correct=2)
    return {
        "pooled": combined,
        "readers": sides,
        "comparisons": {"test_both": {"mix_vs_fixed": {"native": {"difference": 0}}}},
    }


def playback():
    routes = {
        "endpoint_float": "endpoint",
        "stream_int8": "shared",
        "replay_int8": "replay",
        "zero": "endpoint",
        "text": "text",
    }

    def arm(name):
        field = {"mean": 0.4, "median": 0.35, "p95": 1.0, "max": 1.1, "n": 50}
        r = {
            k: dict(field)
            for k in ("encoder", "decoder", "first_token", "tts", "endpoint", "voice", "onset")
        }
        r["encoder"]["mean"] = 0.0015
        return {
            "n": 50,
            "valid": 50,
            "limited": 0,
            "audited_pcm": 50,
            "failures": {},
            "cold_processes": 2,
            "routes": {routes[name]: 50},
            "played": r,
            "capped": {k: field.copy() for k in ["endpoint", "voice"]},
        }

    base = {name: arm(name) for name in routes}
    comparisons = {}
    for name in (
        "stream_int8-endpoint_float",
        "replay_int8-endpoint_float",
        "stream_int8-replay_int8",
        "endpoint_float-text",
        "endpoint_float-zero",
    ):
        comparisons[name] = {
            "endpoint": {"delta": 0},
            "voice": {"delta": 0},
            "valid": 50,
            "same_tokens": 49,
            "same_heard": 50,
            "same_samples": 50,
            "same_text": 49,
            "same_audio": 49,
            "matched": 50,
            "matched_same_tokens": 49,
        }
    return {"arms": base, "contrasts": comparisons}


def view(items, name, arm):
    item = next(row for row in items if row["id"] == name)
    return next(r for r in item["rows"] if r["id"] == arm)["values"]


def test_individual_and_pair_denominators_are_separate():
    panels = charts.binding(binding())
    assert view(panels, "binding_native", "mix") == [2 / 482, 0, 0.5]
    assert view(panels, "binding_reader", "wide") == [1 / 241] * 2
    assert view(panels, "binding_format", "fixed") == [2 / 482] * 4
    assert view(panels, "binding_restricted", "pitch") == [2 / 482, 0.5, 1.0]


def test_paced_clocks_use_all_attempts_and_exact_token_matching():
    panels = charts.playback(playback())
    assert view(panels, "paced_clock", "stream_int8") == [400, 350, 1000]
    assert view(panels, "paced_endpoint", "endpoint_float") == [1.5, 400, 400, 400]
    assert view(panels, "paced_same", "stream_int8-endpoint_float") == [
        1.0,
        49 / 50,
        49 / 50,
        49 / 50,
    ]
    assert view(panels, "paced_valid", "replay_int8") == [1.0, 1.0, 0.0]


@pytest.mark.parametrize(
    "path",
    [
        "pooled.test_both.mix.free_both_orders_correct",
        "readers.FEMALE.legacy.fixed.native_individual",
        "pooled.test_wording.wide.pairs",
        "pooled.test_both.continued.ordered",
        "comparisons.test_both.mix_vs_fixed.native.difference",
        "arms.stream_int8.capped.endpoint.n",
        "arms.zero.valid",
        "arms.replay_int8.played.encoder.n",
        "arms.stream_int8.capped.voice.mean",
        "contrasts.stream_int8-endpoint_float.same_samples",
        "contrasts.replay_int8-endpoint_float.matched_same_tokens",
    ],
)
def test_reject_drift_in_claims(path):
    build, render = (
        (binding, charts.binding)
        if path.startswith(("pooled", "readers", "comparisons"))
        else (playback, charts.playback)
    )
    doc = build()
    *steps, name = path.split(".")
    current = doc
    for step in steps:
        current = current[step]
    current[name] += 1
    with pytest.raises(ValueError):
        render(doc)


def test_reference_correction_does_not_mix_readers_or_credit_ties():
    def values(n):
        return {
            k: {m: n for m in ("strict", "first", "second", "averaged", "hits", "reversed", "ties")}
            for k in ("zero", "raw", "words", "hints", "scrambled", "text", "null")
        }

    doc = {
        "readers": {k: {"test_both": values(n)} for k, n in zip(charts.SPEAKERS, [3, 5])},
        "pooled": {"test_both": values(8)},
    }
    panels = charts.bias(doc)
    assert panels[1]["rows"][0]["values"] == [3 / 241, 5 / 241]
    assert panels[0]["rows"][0]["values"] == [8 / 482, 8 / 482, 8 / 1928]
    doc["pooled"]["test_both"]["zero"]["first"] += 1
    with pytest.raises(ValueError):
        charts.bias(doc)

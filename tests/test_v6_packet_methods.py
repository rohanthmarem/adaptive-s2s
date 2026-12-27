import numpy as np
import pytest

from scripts.v6_packet_methods import Signal, candidate, clocks, gate_passed, signals, thresholds


def example():
    return Signal(
        "example",
        np.array([[1, 0], [1, 0], [0, 1], [0, 2], [-2, 0], [1, 1]], dtype=np.float16),
        np.array([0, 1, 3, 1, 2, 0], dtype=np.float32),
        np.array([[0, 0], [1, 0], [0, 1], [0, 1], [0.5, 0.7], [0.5, 0.5]], dtype=np.float32),
    )


def test_explicit_salience_values_use_past_and_current_only():
    s = signals(example())
    np.testing.assert_allclose(s["cosine"], [0, 0, 1, 0, 1, 1 + 2**-0.5], atol=1e-6)
    np.testing.assert_allclose(s["energy"], [0, 1, 2, 2, 1, 2])
    np.testing.assert_allclose(s["cue_change"], [0, 1, 1, 0, 0.5, 0.2], atol=1e-6)
    np.testing.assert_allclose(s["cue_mass"], [0, 1, 1, 1, 0.7, 0.5])
    np.testing.assert_array_equal(candidate(example(), "energy", threshold=2).ends, [2, 6])
    np.testing.assert_array_equal(candidate(example(), "cosine", threshold=1.5).ends, [5, 6])


def test_thresholds_sample_second_tick_then_every_eighth_training_tick():
    items = [example(), example()]
    rows = thresholds(items)
    for key, values in rows.items():
        assert values == [signals(example())[key][1]] * 6
    with pytest.raises(ValueError):
        thresholds([])


def test_uniform_four_packet_timing_and_controls():
    data = example()
    primary = candidate(data, "uniform4")
    late = candidate(data, "uniform4_late")
    np.testing.assert_array_equal(primary.vectors, late.vectors)
    np.testing.assert_array_equal(primary.ends, [4, 6])
    np.testing.assert_array_equal(primary.released, [3, 5])
    np.testing.assert_array_equal(late.released, [4, 5])
    np.testing.assert_array_equal(candidate(data, "uniform2").ends, [2, 4, 6])
    np.testing.assert_array_equal(candidate(data, "dense").decode(), data.hidden)
    np.testing.assert_array_equal(candidate(data, "lagged").vectors, np.zeros((2, 2)))
    np.testing.assert_array_equal(candidate(data, "offset").ends, [5, 6])
    a = candidate(data, "jitter")
    b = candidate(data, "jitter")
    np.testing.assert_array_equal(a.ends, b.ends)
    for key in ("typo", "learned", "energy"):
        with pytest.raises(ValueError):
            candidate(data, key)


def test_clock_counts_every_byte_and_each_tick_only_once():
    data = example()
    packets = candidate(data, "uniform4")
    row = clocks(data, packets)
    assert row["ticks"] == 6 and row["packets"] == 2
    assert row["bytes"] == 10
    assert row["release_ticks"] == [2, 2, 1, 1, 0, 0, 0, 0]
    assert row["widths"] == [0, 1, 0, 1, 0, 0, 0]
    assert row["mse"] == pytest.approx(np.square(data.hidden.astype("f") - packets.decode()).mean())


def test_pilot_gates_each_team_before_allowing_optimization():
    def result(v):
        return {"by_team": {str(i): [x, x] for i, x in enumerate(v)}, "macro": np.mean(v)}

    assert gate_passed(result([0.4] * 5), result([0.1] * 5))
    assert not gate_passed(result([0.39] * 5), result([0.1] * 5))
    assert not gate_passed(result([0.65] * 5), result([0.1] * 4 + [0.65]))
    with pytest.raises(ValueError):
        gate_passed(result([0.5] * 4), result([0.1] * 4))

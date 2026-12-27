import numpy as np
import pytest

from adaptive_s2s.tick_packets import PacketClock, TickPackets, cuts, pack, read_by


def state(n, width=4):
    return np.random.default_rng(43).normal(size=(n, width)).astype("f")


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 11, 26, 1027])
@pytest.mark.parametrize("hit", [True, False, None])
def test_batch_and_live_clock_see_only_arrived_ticks_and_flush_all(n, hit):
    x = state(n)
    flags = x[:, 0] >= 0 if hit is None else np.full(n, hit)
    stops = cuts(flags)
    packets = pack(x, stops, delayed=True)
    stream = PacketClock()
    visible = []
    for t, (row, flag) in enumerate(zip(x, flags, strict=True)):
        emitted = stream.push(row, flag)
        if emitted is not None:
            assert emitted.end == emitted.release == t
            visible.append(emitted)
    tail = stream.flush()
    assert tail.release == n - 1 and tail.end == n
    visible.append(tail)
    assert stream.flush() is None
    np.testing.assert_array_equal(packets.vectors, np.stack([v.vector for v in visible]))
    np.testing.assert_array_equal(packets.ends, [v.end for v in visible])
    np.testing.assert_array_equal(packets.released, [v.release for v in visible])
    assert packets.lengths.max() <= 7 and packets.lengths.sum() == n
    assert len(packets.vectors) in {n // 4, n // 4 + 1, n // 4 + 2}
    stream.push(x[-1], True)
    assert stream.flush().end == 1


def test_first_qualifying_cut_else_fourth_and_short_tail_without_spurious_cut():
    flags = np.zeros(21, bool)
    flags[[0, 1, 2, 3, 8, 9, 11, 14, 15, 19]] = True
    np.testing.assert_array_equal(cuts(flags), [2, 8, 11, 14, 19, 21])
    np.testing.assert_array_equal(cuts(~np.ones(15, bool)), [5, 9, 13, 15])
    np.testing.assert_array_equal(cuts(np.ones(7, bool)), [2, 6, 7])


def test_maximal_spacing_does_not_merge_tail():
    flags = np.zeros(17, bool)
    flags[[2, 10]] = True
    np.testing.assert_array_equal(cuts(flags), [2, 9, 10, 17])
    np.testing.assert_array_equal(pack(state(17), cuts(flags), delayed=True).lengths, [2, 7, 1, 7])


def test_fixed_timing_reuses_last_decoded_score_until_next_packet_and_never_future():
    x = np.arange(10, dtype=np.float32)[:, None]
    fixed = pack(x, [4, 8, 10], delayed=False)
    np.testing.assert_array_equal(fixed.released, [3, 7, 9])
    np.testing.assert_array_equal(fixed.vectors[:, 0], [1.5, 5.5, 8.5])
    assert fixed.vectors.dtype == np.float16
    assert fixed.lengths.dtype == np.uint8
    assert fixed.decode().dtype == np.float32
    np.testing.assert_array_equal(fixed.decode()[:, 0], [1.5] * 4 + [5.5] * 4 + [8.5] * 2)
    scores = np.arange(1, 11, dtype=np.float32)[:, None]
    np.testing.assert_array_equal(read_by(fixed, scores, 0)[:, 0], [0, 0, 0, 4, 4, 4, 4, 8, 8, 10])
    np.testing.assert_array_equal(read_by(fixed, scores, 2)[:, 0], [0, 2, 3, 4, 4, 6, 7, 8, 9, 10])
    late = pack(x, [4, 8, 10], delayed=True)
    np.testing.assert_array_equal(late.released, [4, 8, 9])
    np.testing.assert_array_equal(read_by(late, scores, 2)[:, 0], [0, 0, 3, 4, 4, 4, 7, 8, 9, 10])
    np.testing.assert_array_equal(read_by(late, scores, 7), scores)


def test_simultaneous_release_uses_both_packets_but_caps_at_target_time():
    packets = pack(state(7), [2, 6, 7], delayed=True)
    np.testing.assert_array_equal(packets.released, [2, 6, 6])
    s = np.arange(1, 8, dtype=np.float32)[:, None]
    np.testing.assert_array_equal(read_by(packets, s, 0)[:, 0], [0, 0, 2, 2, 2, 2, 7])
    np.testing.assert_array_equal(read_by(packets, s, 1)[:, 0], [0, 2, 2, 2, 2, 6, 7])


def test_prefix_does_not_change_an_already_emitted_vector_or_prediction():
    x = state(52)
    for after in range(1, len(x)):
        y = x.copy()
        y[after:] = -1000 * y[after:]
        left, right = [pack(z, cuts(z[:, 0] < 0), delayed=True) for z in (x, y)]
        for field in ("released", "ends", "vectors"):
            np.testing.assert_array_equal(
                getattr(left, field)[left.released < after],
                getattr(right, field)[right.released < after],
            )
        a, b = [read_by(z, z.decode().cumsum(0), 0) for z in (left, right)]
        np.testing.assert_array_equal(a[:after], b[:after])


def test_incomplete_malformed_or_overflowed_payloads_fail_before_decode():
    for ends in ([], [0, 5], [2, 1, 5], [5, 5], [1, 3], [5.0]):
        with pytest.raises(ValueError):
            pack(state(5), ends, delayed=True)
    with pytest.raises(ValueError):
        pack(state(256), [256], delayed=False)
    with pytest.raises(ValueError):
        cuts(np.array([0.1, np.nan]))
    with pytest.raises(ValueError):
        pack(np.full((3, 2), 100000.0), [3], delayed=True)
    with pytest.raises(ValueError):
        TickPackets(state(2).astype(np.float16), np.array([2, 3], np.uint8), np.array([0, 4]))
    p = pack(state(3), [3], delayed=True)
    with pytest.raises(ValueError):
        read_by(p, state(2), 1)
    with pytest.raises(ValueError):
        read_by(p, state(3), -1)

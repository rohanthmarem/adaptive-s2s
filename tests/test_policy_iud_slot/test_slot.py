import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from policy_iud_slot import LEVELS, headroom, metrics, registration, stop


def check(*, available=10.6, free=660, file=5.3, pressure=1, outs=0, growth=0, peak=0, remaining=5, live=False):
    sample = SimpleNamespace(pressure=pressure, free=free, available=available)
    return stop(sample, file, outs, growth, peak * 2**20, remaining, live)


def test_stricter_launch_cannot_borrow_future_rss():
    assert check() is None
    assert check(free=659) == "headroom"
    assert check(available=10.59, peak=300) == "headroom"
    assert check(file=5.29) == "file_backed"
    assert check(growth=1) == "swap_growth"
    assert check(outs=1) == "swapouts"
    assert check(pressure=2) == "pressure"
    assert LEVELS["stable_s"] >= 8


def test_active_limits_keep_original_cap_and_credit_no_more_than_measured_usage():
    assert check(available=10.11, peak=512, file=4, growth=8, live=True) is None
    assert check(available=10.09, peak=512, file=4, growth=8, live=True) == "headroom"
    assert check(free=659.999, live=True) == "headroom"
    assert check(file=3.99, live=True) == "file_backed"
    assert check(outs=1, live=True) == "swapouts"
    assert check(growth=8.01, live=True) == "swap_growth"
    assert check(pressure=2, live=True) == "pressure"
    assert check(peak=2016, live=True) == "memory_cap"
    assert check(remaining=3, live=True) == "deadline"
    assert headroom(9., 9999 * 2**20, True) == 11.


def test_unchanged_prediction_worker_and_native_swap_counter():
    stats = SimpleNamespace(remaining=[0, 0, 0, 317, 0, 2**32])
    assert metrics(stats) == (0., 317)
    record = registration()
    assert record["original"] == "b92da075b5b52841185a45d3245334ee86083ee3a81a317b9b26f77d1de094af"
    for key in ("max_mib", "nice", "pressure", "threads", "start", "end", "cpu"):
        assert record["compute"][key] == record["previous"][key]

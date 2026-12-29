import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_turn_kv_bench as bench


def values(shape, n):
    return np.full(shape, n, dtype=np.float32)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def recorded(domain, index, ticks, final):
    reference = digest(values((3, 8), final)), digest(values(2, final))
    return bench.Clip(domain, index, values(1280 * ticks, 1), reference)


def cases():
    return [
        recorded("cremad", 0, 2, 2),
        recorded("cremad", 8, 1, 2),
        recorded("ravdess", 0, 1, 1),
        bench.Clip("synthetic", 0, values(1280 * 3, 2), None),
    ]


class Lab:
    def __init__(self, fault=None):
        self.elapsed = 0
        self.calls = []
        self.builds = 0
        self.clips = cases()
        self.fault = fault

    def now(self):
        return self.elapsed * 1_000_000, self.elapsed * 500_000

    def prepare(self, arm):
        def build():
            self.builds += 1
            return {side: Listener(self, side) for side in "AB"}, {"model": 37}

        return {"arm": arm}, self.clips, build

    def trace(self):
        models, _ = self.prepare("gated")[2]()
        return list(bench.measure(self.clips, models, self.now, lambda: 42))


class Listener:
    def __init__(self, lab, side):
        self.lab = lab
        self.side = side

    def session(self):
        return Session(self.lab, self.side)


class Session:
    def __init__(self, lab, side):
        self.lab = lab
        self.side = side
        self.history = 0

    def stream(self):
        self.lab.elapsed += 5
        return Turn(self)

    def commit(self, turn):
        self.lab.elapsed += 2
        self.history += 1
        return turn.scores()


class Turn:
    def __init__(self, session):
        self.session = session
        self.value = session.history
        self.count = 0

    def push(self, tick):
        session = self.session
        session.lab.calls.append((session.side, self.count, session.history, digest(tick)))
        if session.side == "B" and session.lab.fault == "push":
            raise RuntimeError("synthetic partial update")
        session.lab.elapsed += 72 if session.side == "A" else 75
        self.count += 1
        self.value += float(tick[0])
        state = SimpleNamespace(offset=4 * self.count)
        if session.side == "A":
            state.layers = [(self, self)]
        else:
            state._lease = SimpleNamespace(layers=[(self, self)])
        self.wave_cache = SimpleNamespace(context=state)
        if session.side == "B" and session.lab.fault == "pcm":
            tick[0] += 1

    def untyped_storage(self):
        return self

    def data_ptr(self):
        return id(self)

    def nbytes(self):
        return 16 * (self.count if self.session.side == "A" else 375)

    def scores(self):
        self.session.lab.elapsed += 1
        mismatch = self.session.side == "B" and self.session.lab.fault == "scores"
        return values((3, 8), self.value + int(mismatch))

    def vector(self):
        self.session.lab.elapsed += 100
        return values(2, self.value)

    def bridge_ticks(self):
        return values((self.count, 8), self.value), values(self.count, 1), values(self.count, 2)


def test_clock_includes_stream_and_commit_excludes_output_proofs():
    lab = Lab()
    rows = lab.trace()
    assert "".join(side for side, *_ in lab.calls) == "ABBAABBAABBAAB"
    assert [row["A"]["wall_ns"] // 1_000_000 for row in rows] == [78, 75, 80, 80, 78, 73, 75]
    assert [row["B"]["cpu_ns"] for row in rows[:3]] == [40500000, 39000000, 41500000]
    for left, right in zip(lab.calls[::2], lab.calls[1::2], strict=True):
        assert left[1:] == right[1:]
    assert [row[2] for row in lab.calls[::2]] == [0, 0, 1, 0, 0, 0, 0]
    result = bench.replay(lab.clips, rows)
    real = result["recorded"]
    assert real["turns"] == 3 and real["ticks"] == 4
    assert real["stock"]["all"]["p50_ms"] == 79
    assert real["stock"]["all"]["p95_ms"] == real["stock"]["all"]["max_ms"] == 80
    assert real["stock"]["all"]["misses"] == 0
    assert real["stock"]["all"]["p95_within_deadline"] is True
    assert real["cached"]["all"]["p95_within_deadline"] is False
    assert real["cached"]["all"]["misses"] == real["paired"]["new_misses"] == 3
    assert real["stock"]["all"]["cpu_ms"] == 156.5
    assert real["stock"]["first"]["ticks"] == 3
    assert real["stock"]["after_32"] is None
    assert real["paired"]["AB"]["ticks"] == real["paired"]["BA"]["ticks"] == 2
    assert result["synthetic"]["ticks"] == 3
    assert real["exact"]["sealed_turns"] == real["exact"]["bridge_turns"] == 3
    assert result["synthetic"]["exact"]["sealed_turns"] == 0
    assert result["synthetic"]["exact"]["scores_and_vectors"] == 3
    assert result["peak_rss_bytes"] == 42
    assert real["stock"]["max_kv_bytes"] == 32
    assert real["cached"]["max_kv_bytes"] == 6000


def test_late_ticks_and_elapsed_quarters_are_separate():
    lab = Lab()
    lab.clips[3] = bench.Clip("synthetic", 0, values(1280 * 40, 2), None)
    rows = lab.trace()
    for row in rows[-10:]:
        row["B"]["wall_ns"] += 10_000_000
    report = bench.replay(lab.clips, rows)["synthetic"]
    assert report["cached"]["after_32"]["ticks"] == 8
    assert report["cached"]["drift_p50_ms"] == 10
    assert report["paired"]["new_misses"] == 11


@pytest.mark.parametrize(
    "fault",
    [
        "extra", "short", "order", "input", "wall", "cpu", "scores", "bridge", "reference",
        "kv", "vector", "swapped", "peak",
    ],
)
def test_replay_rejects_drift_at_the_offending_pair(fault):
    lab = Lab()
    rows = lab.trace()
    if fault == "extra":
        rows.append(rows[-1])
    elif fault == "short":
        rows.pop()
    elif fault == "order":
        rows[2]["order"] = "BA"
    elif fault == "input":
        lab.clips[0].pcm[1] -= 1
    elif fault == "reference":
        lab.clips[2] = recorded("ravdess", 0, 1, 7)
    elif fault == "bridge":
        rows[-1]["B"]["bridge"] = "0" * 64
    elif fault == "scores":
        rows[0]["B"]["scores"] = "f" * 64
    elif fault == "vector":
        rows[0]["A"]["vector"] = "e" * 64
    elif fault == "kv":
        rows[-1]["B"]["kv_bytes"] -= 16
    elif fault == "swapped":
        rows.reverse()
    elif fault == "peak":
        rows[0]["peak_rss_bytes"] = -1
    else:
        rows[2]["A"][fault + "_ns"] = -1
    with pytest.raises(ValueError):
        bench.replay(lab.clips, rows)


def test_verify_replays_raw_clocks_and_inputs_without_a_second_model_run(tmp_path):
    lab = Lab()
    root = tmp_path / "gated"
    result = bench.run(root, "gated", False, lab.prepare, lab.now, lambda: 42)
    assert bench.run(root, "gated", True, lab.prepare) == result
    assert lab.builds == 1 and len(lab.calls) == 14
    with pytest.raises(FileExistsError):
        bench.run(root, "gated", False, lab.prepare)
    with pytest.raises(ValueError):
        bench.run(root, "deep", True, lab.prepare)
    path = root / "ticks.jsonl"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"78000000", b"77000000", 1))
    with pytest.raises(ValueError):
        bench.run(root, "gated", True, lab.prepare)
    path.write_bytes(original)
    lab.clips[-1].pcm[0] = 0
    with pytest.raises(ValueError):
        bench.run(root, "gated", True, lab.prepare)
    assert lab.builds == 1


@pytest.mark.parametrize("fault", ["scores", "pcm"])
def test_failure_is_terminal_and_preserves_the_first_pair(tmp_path, fault):
    lab = Lab(fault)
    root = tmp_path / "gated"
    with pytest.raises(ValueError):
        bench.run(root, "gated", False, lab.prepare, lab.now, lambda: 42)
    assert len(lab.calls) == 2
    assert (root / "failure.json").is_file()
    assert len((root / "ticks.jsonl").read_text().splitlines()) == 1
    assert not (root / "summary.json").exists()
    with pytest.raises(FileExistsError):
        bench.run(root, "gated", False, lab.prepare)
    assert lab.builds == 1


def test_incomplete_update_retains_completed_side_clock_and_location(tmp_path):
    lab = Lab("push")
    root = tmp_path / "gated"
    with pytest.raises(RuntimeError):
        bench.run(root, "gated", False, lab.prepare, lab.now, lambda: 42)
    record = json.loads((root / "failure.json").read_bytes())
    assert record["side"] == "B" and record["tick"] == 0
    assert record["completed"] == {"A": {"wall_ns": 78000000, "cpu_ns": 39000000}}
    assert (root / "ticks.jsonl").read_bytes() == b""
    with pytest.raises(ValueError):
        bench.run(root, "gated", True, lab.prepare)
    assert lab.builds == 1


def test_unknown_arm_is_never_silently_promoted_to_gated(tmp_path):
    lab = Lab()
    with pytest.raises(ValueError):
        bench.run(tmp_path / "wrong", "wrong", False, lab.prepare, lab.now, lambda: 42)
    assert not lab.builds


def test_preregistered_counts_and_independent_seeded_waveform():
    spec = json.loads(Path("experiments/decode/turn_kv/protocol.json").read_bytes())
    lengths = [n for row in spec["real_ticks"].values() for n in row]
    assert len(lengths) == 22 and sum(lengths) == 952
    assert [len(row) for row in spec["real_ticks"].values()] == [10, 10, 2]
    wave = bench.synthetic(spec)
    assert wave.domain == "synthetic" and wave.pcm.shape == (375 * 1280,)
    assert wave.pcm.dtype == np.float32 and np.isfinite(wave.pcm).all()
    assert np.array_equal(bench.synthetic(spec).pcm, wave.pcm)
    assert np.std(wave.pcm) == pytest.approx(0.075, abs=0.001)


def test_full_length_reserved_storage_and_order_balance():
    lab = Lab()
    lab.clips[-1] = bench.Clip("synthetic", 0, values(1280 * 375, 2), None)
    result = bench.replay(lab.clips, lab.trace())["synthetic"]
    assert result["stock"]["max_kv_bytes"] == result["cached"]["max_kv_bytes"] == 6000
    assert result["stock"]["after_32"]["ticks"] == 343
    assert result["cached"]["after_187"]["ticks"] == 188
    assert [result["paired"][order]["ticks"] for order in ("AB", "BA")] == [188, 187]
    assert result["paired"]["cached_minus_stock"]["p50_ms"] == 3


@pytest.mark.parametrize("fault", ["ticks", "prior", "delay", "fidelity", "arm", "missing"])
def test_refuse_unqualified_or_mismatched_prior_before_building_a_model(fault):
    cohort = {"test": [3, 4]}
    row = {
        "ticks": [3, 4],
        "time": {"ticks": 7, "p95": 50.0},
        "turns": 2,
        "pass": True,
        "score_max_error": 0.01,
        "vector_mean_error": 0.0001,
        "top1": 6,
        "comparisons": 6,
    }
    study = {"records": {"test": "1" * 64}, "corpora": {"test": row, "all": row}}
    prior = {"inputs": {"p": 1}, "arms": {"pair": study}}
    limits = {
        "top_label_agreement": 0.98, "vector_mean_error": 0.001,
        "score_max_error": 0.05, "p95_ms": 80,
    }
    bench.check_prior(prior, {"p": 1}, "pair", cohort, limits)
    if fault == "ticks":
        row["ticks"] = [4, 3]
    elif fault == "prior":
        prior["inputs"] = {"p": 2}
    elif fault == "delay":
        row["time"]["p95"] = 80.1
    elif fault == "fidelity":
        row["score_max_error"] = 0.06
    elif fault == "missing":
        study["records"].clear()
    else:
        prior["arms"] = {"gated": prior["arms"]["pair"]}
    with pytest.raises(ValueError):
        bench.check_prior(prior, {"p": 1}, "pair", cohort, limits)

import argparse
import fcntl
import json
import os
import resource
import signal
import sys
import unittest
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

from inkling_duplex.tone_greedy import ToneGreedy, _codes, _support_mask, _TILE
from inkling_duplex.tone_mlx import Layout, ToneMLX, code_weights

PLAN = ROOT / "experiments/decode/tone_greedy/plan.json"
OUTPUT = ROOT / "out/decode/tone_greedy"
LEASE = "D23 synthetic tone selection"
SMALL = Layout(width=3, rank=1, size=3, vocab=9, reserved_start=7)
IDS = [6, 1, 4]
MIX = [0.5, 0.125, 0.25, 0.125]


def _state():
    import numpy as np

    return {
        "A": np.zeros((1, 3), np.float32),
        "b": np.ones(1, np.float32),
        "G": np.array([[1], [-1], [0], [0]], np.float32),
        "B": np.array([[-4], [2], [2]], np.float32),
    }


def _random_state(rng, layout):
    import numpy as np

    def values(shape, scale):
        return rng.normal(0, scale, size=shape).astype(np.float32)

    state = {
        "A": values((layout.rank, layout.width), layout.width ** -0.5),
        "b": values(layout.rank, 0.25),
        "G": values((4, layout.rank), 1.0),
        "B": values((layout.size, layout.rank), 0.25),
    }
    return state, rng.choice(layout.reserved_start, layout.size, replace=False).astype(np.int64)


def _dense(base, ids, corrected):
    import numpy as np

    scores = np.broadcast_to(base, (len(corrected), base.shape[1])).astype(np.float32, copy=True)
    scores[:, ids] = corrected
    return scores.argmax(axis=1)


def _keys(scores):
    import numpy as np

    bits = scores.astype(np.float32).view(np.uint32)
    sign = np.uint32(0x80000000)
    magnitude = bits & ~sign
    keys = np.where(bits & sign, ~bits, bits ^ sign)
    keys[magnitude == 0] = sign
    keys[magnitude > 0x7F800000] = 0xFFFFFFFF
    return keys


def _tiled(base, ids, corrected):
    import numpy as np

    rows, vocab = base.shape
    outside = _keys(base)
    mask = _support_mask(ids, vocab)
    excluded = np.unpackbits(mask.view(np.uint8), bitorder="little")[:vocab].astype(bool)
    outside[:, excluded] = 0
    tiles = np.pad(outside, ((0, 0), (0, -vocab % _TILE))).reshape(rows, -1, _TILE)
    winners = tiles.argmax(axis=2) + np.arange(tiles.shape[1]) * _TILE
    partials = tiles.max(axis=2)
    shape = (len(corrected), tiles.shape[1])
    scores = np.concatenate((np.broadcast_to(partials, shape), _keys(corrected)), axis=1)
    tokens = np.concatenate((np.broadcast_to(winners, shape), np.broadcast_to(ids, corrected.shape)), axis=1)
    return np.where(scores == scores.max(axis=1, keepdims=True), tokens, vocab).min(axis=1)


def _adversaries():
    import numpy as np

    ids = np.array(IDS, np.int32)
    base = np.full((10, 9), -7.0, np.float16)
    base[:, ids] = [32, 21, 20]
    base[1, 3] = 1
    base[2, 2] = -0.0
    base[3, 0] = -0.0
    base[4, :] = -np.inf
    base[5, 3] = np.inf
    base[6, 5] = np.nan
    base[7, 7] = np.nan
    base[8, 0] = 1
    base[9, 8] = -3
    corrected = np.array([
        [3, 3, 3], [-1, -2, -3], [-0.0, 0.0, -0.0], [0.0, 0.0, -0.0],
        [-np.inf] * 3, [np.inf, np.inf, -1], [np.nan, 0, 1], [np.nan, np.nan, 0],
        [np.nextafter(np.float32(1), np.float32(2)), 1, 1], [-5, -7, -9],
    ], np.float32)
    yield base, ids, corrected, [1, 3, 1, 0, 0, 1, 5, 1, 6, 8]
    yield base[:1], ids, corrected[:2], [1, 6]
    yield np.zeros((1, 3), np.float32), np.array([2, 0, 1], np.int32), np.array(
        [[-np.inf] * 3, [5, 1, 5]], np.float32
    ), [0, 1]
    base = np.zeros((1, 2 * _TILE + 3), np.float32)
    ids = np.arange(_TILE, -1, -1, dtype=np.int32)
    base[0, ids] = 99
    base[0, -1] = np.nextafter(np.float32(0), np.float32(1))
    yield base, ids, np.full((1, len(ids)), -1, np.float32), [2 * _TILE + 2]
    base = np.full((1, 256 * _TILE + 1), -np.inf, np.float32)
    ids = np.array([33, _TILE - 1, 0], np.int32)
    base[0, ids] = 10
    base[0, -1] = 8
    yield base, ids, np.array([[7, 6, 5], [7, 8, 8]], np.float32), [256 * _TILE, 0]


class ToneGreedyTests(unittest.TestCase):
    def test_real_support_validation_precedes_metal_import(self):
        import numpy as np

        for ids in ([6, 6, 1], [6, -1, 1], [7, 1, 0], [6, 1], [6, 1, 2**32 + 1],
                    np.array(IDS, np.int32), np.array(IDS, np.float64), np.array([IDS])):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "unique int64"):
                ToneGreedy(_state(), ids, layout=SMALL)

    def test_mixture_and_integer_batch_are_distinct(self):
        import numpy as np

        np.testing.assert_array_equal(code_weights(_codes(MIX)), [MIX])
        np.testing.assert_array_equal(code_weights(_codes([0, 1, 2, 3])), np.eye(4))
        for codes in ([0.1] * 4, [-0.5, 0.5, 0.5, 0.5], [0.0, 1.0, 0.0, np.nan], [0.5, 0.5]):
            with self.subTest(codes=codes), self.assertRaises(ValueError):
                code_weights(_codes(codes))

    def test_mask_duplicate_words_and_unaligned_end(self):
        import numpy as np

        ids = np.array([32, 64, 33, 31, 0, 63, 30], np.int32)
        self.assertEqual(_support_mask(ids, 65).tolist(), [0xC0000001, 0x80000003, 1])

    def test_global_order_and_suppression(self):
        for base, ids, corrected, expected in _adversaries():
            self.assertEqual(_dense(base, ids, corrected).tolist(), expected)
            self.assertEqual(_tiled(base, ids, corrected).tolist(), expected)

    def test_tiled_partition_matches_scatter_for_context_mixtures(self):
        import numpy as np

        rng = np.random.default_rng(2301)
        for layout in (SMALL, Layout(32, 5, 257, 1033, 1025), Layout()):
            state, ids = _random_state(rng, layout)
            hidden = rng.normal(size=(4, layout.width)).astype(np.float32)
            h = hidden / np.sqrt(np.mean(hidden**2, axis=1, keepdims=True) + 1e-6)
            features = np.tanh(h @ state["A"].T + state["b"])
            codes = state["G"] - state["G"].mean(axis=0)
            for dtype in (np.float16, np.float32):
                for rows in (1, 4):
                    base = rng.normal(size=(rows, layout.vocab)).astype(dtype)
                    for weights in (np.eye(4, dtype=np.float32), rng.dirichlet(np.ones(4), size=4)):
                        gate = code_weights(weights) @ codes
                        delta = (features[:rows] * gate) @ state["B"].T
                        corrected = base[:, ids].astype(np.float32) + delta
                        actual = _tiled(base, ids.astype(np.int32), corrected)
                        np.testing.assert_array_equal(actual, _dense(base, ids, corrected))


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _checked_calls(mx, dense, fast, ids, x, base, codes, *, shared=False, expected=None, first=None):
    import numpy as np

    weights = np.asarray(codes)
    if weights.ndim == 1 and weights.dtype.kind == "f":
        weights = weights[None, :]
    original = dense.prepare(weights)
    compact = fast.prepare(codes)
    h, y = x, base
    if shared:
        h = mx.broadcast_to(x, (len(weights), x.shape[1]))
        y = mx.broadcast_to(base, (len(weights), base.shape[1]))
    reference = partial(dense.argmax, h, y, original)
    candidate = partial(fast.shared if shared else fast.argmax, x, base, compact)
    if first is not None:
        mx.eval(original._gate, compact._gate, h, y)
        begin = perf_counter_ns()
        initial = reference().tolist()
        middle = perf_counter_ns()
        observed = candidate().tolist()
        end = perf_counter_ns()
        _require(initial == observed, "first_call")
        first.update(dense=middle - begin, compact=end - middle)
        expected = initial
    gathered = mx.take(dense(h, y, original), mx.array(ids, mx.int32), axis=1)
    corrected = fast._corrected(x, base, compact, shared=shared)
    _require(corrected.dtype == gathered.dtype == mx.float32, "score_precision")
    _require(np.array_equal(np.asarray(gathered).view(np.uint32), np.asarray(corrected).view(np.uint32)),
             "support_bits")
    actual, baseline = candidate(), reference()
    target = baseline.tolist()
    _require(baseline.dtype == actual.dtype == mx.uint32 and actual.tolist() == target, "token_parity")
    _require(expected is None or target == expected, "known_winner")
    if shared:
        singles = [dense.argmax(x, base, dense.prepare(weights[i:i + 1])).item() for i in range(len(weights))]
        _require(singles == target, "serial_token_parity")
    return reference, candidate, target


def _apple_edges(mx):
    import numpy as np

    rows = 0
    for base, ids, corrected, expected in _adversaries():
        width = base.shape[1]
        layout = Layout(3, 1, len(ids), width, width)
        state = _state() | {"B": np.zeros((len(ids), 1), np.float32)}
        head = ToneGreedy(state, ids.astype(np.int64), layout=layout)
        dtypes = (np.float32, np.float16) if base.dtype == np.float16 else (np.float32,)
        for dtype in dtypes:
            raw, values = mx.array(base.astype(dtype)), mx.array(corrected)
            full = mx.broadcast_to(raw, (len(expected), width)).astype(mx.float32)
            adjusted = mx.put_along_axis(full, mx.array(ids)[None, :], values, axis=1)
            _require(mx.argmax(adjusted, axis=-1).tolist() == expected, "dense_edge")
            _require(head._select(raw, values).tolist() == expected, "compact_edge")
            rows += len(expected)
    state, support = _state(), np.array(IDS, np.int64)
    dense = ToneMLX(state, support, layout=SMALL)
    fast = ToneGreedy(state, support, layout=SMALL)
    state["B"].fill(0)
    support[:] = 0
    x = mx.zeros((1, 3), mx.float16)
    base = mx.array([[-8, 0, 0.25, -1, 0, -2, 1, -5, -3]], mx.float16)
    for codes, winner in (([0], 1), ([1], 6), (MIX, 1), ([2], 6), ([0], 1)):
        _checked_calls(mx, dense, fast, IDS, x, base, codes, expected=[winner])
        rows += 1
    _checked_calls(mx, dense, fast, IDS, x, base, [0, 1, 2, 3], shared=True, expected=[1, 6, 6, 6])
    _require(fast.argmax(None, base, bypass=True).tolist() == [6], "bypass")
    for invalid in (
        partial(fast.argmax, x, base, dense.prepare([0])),
        partial(fast.argmax, x, base, fast.prepare([0, 1])),
        partial(fast.shared, mx.repeat(x, 2, axis=0), mx.repeat(base, 2, axis=0), fast.prepare([1])),
        partial(fast.argmax, x, base.astype(mx.int32), fast.prepare([0])),
        partial(fast.argmax, x, base[:, :-1], fast.prepare([0])),
    ):
        try:
            invalid()
        except ValueError:
            continue
        raise ValueError("invalid_input_accepted")
    return rows + 4


def _summary(values):
    ordered = sorted(values)
    return dict(p50=median(values), p95=ordered[(95 * len(values) - 1) // 100], maximum=ordered[-1],
                total=sum(values))


def _measure(mx, cases, settings):
    for step in range(settings["warm_pairs"]):
        for calls in cases:
            for arm in (step % 2, 1 - step % 2):
                _require(calls[arm]().tolist() == calls[2], "warm_parity")
    mx.synchronize()
    arms = ("dense", "compact")
    wall, cpu, peaks = [[], []], [[], []], [[], []]
    first = []
    for step in range(settings["repetitions"]):
        for index, calls in enumerate(cases):
            start = (step + index) % 2
            first.append(start)
            for arm in (start, 1 - start):
                mx.reset_peak_memory()
                active = mx.get_active_memory()
                begin_cpu = process_time_ns()
                begin = perf_counter_ns()
                tokens = calls[arm]().tolist()
                elapsed = perf_counter_ns() - begin
                used = process_time_ns() - begin_cpu
                _require(tokens == calls[2], "measured_parity")
                peaks[arm].append(max(0, mx.get_peak_memory() - active))
                wall[arm].append(elapsed)
                cpu[arm].append(used)
    result = {
        name: dict(wall_ns=_summary(wall[i]), cpu_ns=_summary(cpu[i]), peak_extra_bytes=max(peaks[i]),
                   wall_samples_ns=wall[i], cpu_samples_ns=cpu[i])
        for i, name in enumerate(arms)
    }
    before, after = result["dense"], result["compact"]
    order = {}
    for i, name in enumerate(arms):
        group = [[t for t, leading in zip(row, first, strict=True) if leading == i] for row in wall]
        order[name + "_first"] = median(group[1]) / median(group[0])
    p50, p95 = (after["wall_ns"][k] / before["wall_ns"][k] for k in ("p50", "p95"))
    cost = after["cpu_ns"]["total"] / before["cpu_ns"]["total"]
    return result | dict(
        pairs=len(first), rows_per_call=len(cases[0][2]), compact_wins=sum(b < a for a, b in zip(*wall, strict=True)),
        p50_ratio=p50, p95_ratio=p95, cpu_ratio=cost, order_p50_ratio=order,
        qualifies=(p50 <= settings["p50_ratio"] and p95 <= settings["p95_ratio"]
                   and max(order.values()) <= settings["order_ratio"] and cost <= settings["cpu_ratio"]),
    )


def _apple(settings):
    import mlx.core as mx
    import numpy as np

    _require(mx.is_available(mx.gpu) and mx.default_device() == mx.gpu, "metal_required")
    rng = np.random.default_rng(settings["seed"])
    layout = Layout()
    state, ids = _random_state(rng, layout)
    hidden = rng.normal(size=(settings["contexts"], layout.width)).astype(np.float32)
    logits = rng.normal(size=(len(hidden), layout.vocab)).astype(np.float32)
    for i in range(0, len(logits), 2):
        logits[i, ids[i]] = logits[i].max()
    dense, fast = ToneMLX(state, ids), ToneGreedy(state, ids)
    cases = {}
    startup = {}
    for dtype in (np.float16, np.float32):
        x, base = mx.array(hidden.astype(dtype)), mx.array(logits.astype(dtype))
        mx.eval(x, base)
        for mode in ("hard", "mixture", "shared"):
            name = dtype.__name__ + "_" + mode
            calls = cases[name] = []
            startup[name] = {}
            for i in range(len(hidden)):
                h, y = x[i:i + 1], base[i:i + 1]
                codes = {"hard": [i % 4], "mixture": MIX, "shared": [0, 1, 2, 3]}[mode]
                calls.append(_checked_calls(mx, dense, fast, ids, h, y, codes, shared=mode == "shared",
                                            first=startup[name] if i == 0 else None))
    edges = _apple_edges(mx)
    posterior = rng.dirichlet(np.ones(4), size=4).astype(np.float32)
    for static in (True, False):
        d, f = ToneMLX(state, ids, static=static), ToneGreedy(state, ids, static=static)
        for h_type, y_type in ((mx.float16, mx.float32), (mx.float32, mx.float16)):
            h = mx.array(hidden[:4].T.copy(), h_type).T
            y = mx.array(logits[:4].T.copy(), y_type).T
            _checked_calls(mx, d, f, ids, h, y, posterior)
            _checked_calls(mx, d, f, ids, h[:1], y[:1], posterior, shared=True)
            edges += 8
    mx.synchronize()
    checked = sum(len(pair[2]) for group in cases.values() for pair in group)
    _require(edges == settings["edge_rows"] and checked == settings["benchmark_rows"], "case_count")
    report = dict(edge_rows=edges, benchmark_rows=checked, first_call_ns=startup,
                  setup_peak_bytes=mx.get_peak_memory(), decoder_measured=False)
    results = report["comparisons"] = {name: _measure(mx, group, settings) for name, group in cases.items()}
    report["eligible_for_followup"] = {
        mode: all(results[dtype + "_" + mode]["qualifies"] for dtype in ("float16", "float32"))
        for mode in ("hard", "mixture", "shared")
    }
    mx.synchronize()
    return report


def _worker(plan, ticket, folder):
    from scripts.synthesis_first_audio_v11 import capture_guard as control
    from scripts.synthesis_first_audio_v11.capture_io import write_once
    from scripts.v6_reply_draft_inputs import fixed

    parent = os.getppid()
    grant = json.loads(fixed(folder / "launch.json", os.environ["D23_LAUNCH"]))
    _require(grant == ticket | {"parent": parent} and os.getpid() == os.getpgrp()
             and all(os.environ.get(k) == "1" for k in control.protected.THREAD_LIMITS)
             and os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
             and os.environ["CUDA_VISIBLE_DEVICES"] == "" and not (folder / "result.json").exists(),
             "worker_authority")
    write_once(folder / "started.json", {"worker": os.getpid()})
    apple = ticket["stage"] == "apple"
    if apple:
        lease = Path.home() / ".cache/adaptive-s2s/local-llm-gpu.lock"
        _require(lease.read_text().strip() == f"{LEASE} (launcher PID {parent})", "gpu_lease")
    sys.path[:0] = [str(ROOT / p) for p in plan["python_path"]]
    packages = plan["stages"][ticket["stage"]]["runtime"]
    _require({p: version(p) for p in packages} == packages, "package_version")
    if apple:
        product = _apple(plan["benchmark"])
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ToneGreedyTests)
        _require(suite.countTestCases() == plan["cpu_tests"], "test_count")
        result = unittest.TextTestRunner(failfast=True, verbosity=2).run(suite)
        _require(result.wasSuccessful() and not result.skipped and not result.expectedFailures
                 and result.testsRun == plan["cpu_tests"] and "mlx" not in sys.modules, "cpu_equivalence")
        product = {"cpu_tests": result.testsRun}
    _require(not {"mlx_lm", "torch", "transformers", "safetensors"}.intersection(sys.modules), "model_import")
    write_once(folder / "product.json", product)


def _supervise(plan, ticket, folder):
    from scripts.synthesis_first_audio_v11 import capture_guard as control
    from scripts.synthesis_first_audio_v11.capture_io import write_once
    from scripts.v6_reply_draft_inputs import check_host, fixed

    stage = ticket["stage"]
    start, end = (datetime.fromisoformat(ticket[key]) for key in ("start", "end"))
    bounds = (start, end, plan["stages"][stage]["cap_mib"])
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_once(folder / "attempt.json", ticket)
    record = ticket | {"passed": False, "status_guard": {}}
    guard = None
    try:
        with patch.object(control.protected, "bounds", return_value=bounds):
            guard = control.protected.Reservation("measure")
        guard.check(launch=True)
        check_host()
        control.Status(guard, record["status_guard"]).status()
        guard.preflight()
        check_host()
        with control.acquire_gpu(LEASE) if stage == "apple" else nullcontext():
            guard.check(launch=True)
            grant = ticket | {"parent": os.getpid()}
            guard.env["D23_LAUNCH"] = write_once(folder / "launch.json", grant)
            guard.command("d23_" + stage, [sys.executable, "-I", "-B", "-u", *sys.argv])
        fixed(PLAN, ticket["plan_sha256"])
        for name, sha in plan["pins"].items():
            fixed(ROOT / name, sha)
        product = json.loads((folder / "product.json").read_bytes())
        guard.check()
        record.update(passed=True, product=product)
    except BaseException as exc:
        record["failure"] = str(exc) if isinstance(exc, (ValueError, SystemExit)) else type(exc).__name__
        raise
    finally:
        if guard is not None:
            record["guard"] = guard.receipt()
        record["released"] = datetime.now(UTC).isoformat()
        seal = write_once(folder / "result.json", record)
        print("D23 release", stage, record["passed"], seal, flush=True)


def main():
    from scripts.synthesis_first_audio_v11.guard import stop
    from scripts.v6_reply_draft_inputs import fixed

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("cpu", "apple"))
    parser.add_argument("--start-utc", type=datetime.fromisoformat, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--cpu-sha256")
    args = parser.parse_args()
    child = "D23_LAUNCH" in os.environ
    _require(sys.platform == "darwin" and sys.flags.isolated and sys.dont_write_bytecode
             and sys.flags.no_site == (not child) and Path.cwd() == ROOT
             and os.getpriority(os.PRIO_PROCESS, 0) == 19
             and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    plan = json.loads(fixed(PLAN, args.plan_sha256))
    for name, sha in plan["pins"].items():
        fixed(ROOT / name, sha)
    start = args.start_utc
    end = start + timedelta(seconds=plan["stages"][args.stage]["seconds"])
    _require(start.tzinfo == UTC and start <= datetime.now(UTC) < end, "window")
    folder = OUTPUT / args.stage
    _require(folder.resolve() == folder, "output_path")
    if args.stage == "apple":
        prior = json.loads(fixed(OUTPUT / "cpu/result.json", args.cpu_sha256))
        _require(prior["passed"] is True and prior["stage"] == "cpu"
                 and prior["product"] == {"cpu_tests": plan["cpu_tests"]}
                 and prior["plan_sha256"] == args.plan_sha256
                 and datetime.fromisoformat(prior["released"]) <= start, "cpu_gate")
    else:
        _require(args.cpu_sha256 is None, "unexpected_prior")
    ticket = dict(stage=args.stage, start=start.isoformat(), end=end.isoformat(),
                  plan_sha256=args.plan_sha256, cpu_sha256=args.cpu_sha256)
    if child:
        from scripts.synthesis_first_audio_v11.capture_io import write_once

        try:
            _worker(plan, ticket, folder)
        except BaseException as error:
            write_once(folder / "failure.json", {"type": type(error).__name__, "reason": str(error)[:512]})
            raise
    else:
        signal.signal(signal.SIGTERM, stop)
        with (ROOT / "experiments/decode/live_asr/implementation.json").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _supervise(plan, ticket, folder)


if __name__ == "__main__":
    main()

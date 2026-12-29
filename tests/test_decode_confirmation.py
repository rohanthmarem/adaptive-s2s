from __future__ import annotations

import hashlib
import sys
import unittest
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def setUpModule():
    global ARMS, COLD, HISTOGRAM, IDS, PRIOR_IDS, admit, duplicates, ordering, require_fallback, verify_signatures
    global analyze, gates, row_evidence
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
        unittest.addModuleCleanup(sys.path.remove, scripts)
    from decode_confirm.design import ARMS, COLD, HISTOGRAM, IDS, PRIOR_IDS, admit, duplicates, ordering
    from decode_confirm.design import require_fallback, verify_signatures
    from decode_confirm.score import analyze, gates, row_evidence


def synthetic():
    references = [dict(index=i, shape=[111, 6], steps=3, limited=False, ids_sha256=f"{i:064x}", stop=100) for i in IDS]
    rows = []
    for mirror in (0, 1):
        for _, index, arm in ordering(mirror):
            first = (50 if arm == "sme" else 100) * (IDS.index(index) + 1)
            rows.append(dict(mirror=mirror, index=index, arm=arm, ids_sha256=f"{index:064x}",
                             stop=100, steps=3, limited=False, updates=36, projections=150 if arm == "sme" else 0,
                             misses=0, trim=[1] * 3, hook=[0] * 3, generation_first=[first - 1] * 3, first=[first] * 3,
                             later=[[3] * 3, [4] * 3], generation_full=[first + 6] * 3, materialize=[1] * 3,
                             full=[first + 8] * 3, native_threads=1))
    return rows, references


class Confirmation(unittest.TestCase):
    def test_selection_and_balance(self):
        self.assertEqual(set(IDS) | set(PRIOR_IDS), set(range(50)))
        self.assertEqual(len(set(IDS)), 42)
        self.assertEqual(sum(HISTOGRAM.values()), 42)
        self.assertEqual(set(m for m, _ in HISTOGRAM), set(range(111, 119)))
        self.assertEqual(list(COLD.values()), [(1, "d15"), (1, "sme"), (49, "sme"), (49, "d15")])
        first = list(ordering(0))
        second = list(ordering(1))
        self.assertEqual([(1, i, a) for _, i, a in reversed(first)], second)
        self.assertEqual([r[2] for r in first[:8]], ["d15", "sme", "sme", "d15", "sme", "d15", "d15", "sme"])
        for rows in (first, second):
            self.assertEqual(len(rows), 84)
            for arm in ARMS:
                self.assertEqual(sum(row[2] == arm for row in rows[::2]), 21)
                self.assertEqual({i for _, i, a in rows if a == arm}, set(IDS))

    def test_duplicates_are_retained(self):
        previous = [("a" * 64, f"{100+i:064x}") for i in PRIOR_IDS]
        current = [("a" * 64, f"{i:064x}") for i in IDS]
        inventory = duplicates(current, previous)
        self.assertTrue(inventory["all_distinct"])
        self.assertEqual(inventory["unique_ids"], 1)
        current[1] = current[0]
        current[2] = previous[0]
        inventory = duplicates(current, previous)
        self.assertFalse(inventory["all_distinct"])
        self.assertEqual(inventory["unique_pairs"], 41)
        self.assertEqual(inventory["repeated_from_prior"], 1)
        self.assertEqual(inventory["first_new_ids"], [1, *IDS[3:]])

    def test_nearest_rank_and_no_pooling(self):
        rows, references = synthetic()
        report = analyze(rows, references, {"all_distinct": True})
        self.assertTrue(report["warm_passed"])
        for sweep in report["sweeps"]:
            self.assertEqual(sweep["d15"]["first"]["wall"]["p50"], 2150)
            self.assertEqual(sweep["d15"]["first"]["wall"]["p95"], 4000)
            self.assertEqual(sweep["sme"]["first"]["wall"]["p95"], 2000)
            self.assertEqual(sweep["paired"]["first"]["faster"], 42)
        for row in rows:
            if row["arm"] == "sme" and row["mirror"] == 1:
                for key in ("generation_first", "generation_full", "first", "full"):
                    row[key] = [v + 5000 for v in row[key]]
        report = analyze(rows, references, {"all_distinct": True})
        self.assertFalse(report["warm_passed"])
        self.assertTrue(report["sweeps"][0]["passed"])
        self.assertFalse(report["sweeps"][1]["passed"])

    def test_boundaries(self):
        baseline = {name: {"wall": {"p50": 100, "p95": 100, "total": 100}, "cpu": {"total": 100}}
                    for name in ("first", "full", "later")}
        candidate = {name: {"wall": {"p50": 80, "p95": 80, "total": 80}, "cpu": {"total": 80}}
                     for name in ("first", "full", "later")}
        candidate["later"]["wall"].update(p50=105, p95=110)
        report = dict(d15=baseline, sme=candidate)
        self.assertTrue(all(gates(report).values()))
        for section, metric, stat in [("first", "wall", "p95"), ("full", "cpu", "total"),
                                      ("later", "wall", "p50"), ("later", "wall", "p95")]:
            candidate[section][metric][stat] += 1
            self.assertFalse(all(gates(report).values()))
            candidate[section][metric][stat] -= 1

    def test_fail_closed(self):
        rows, references = synthetic()
        row = rows[1]
        for field, invalid in [("stop", 0), ("ids_sha256", "0" * 64), ("limited", True), ("updates", 35),
                               ("projections", 149), ("misses", 1), ("native_threads", 0),
                               ("trim", [-1] * 3), ("first", [100] * 3), ("later", [[1] * 3])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                row_evidence({**row, field: invalid}, references[0])
        with self.assertRaises(ValueError):
            analyze(rows[:-1], references, {"all_distinct": True})
        with self.assertRaises(ValueError):
            analyze(rows[::-1], references, {"all_distinct": True})

    def test_windows_and_decline(self):
        window = {"stage": "checks", "opens": "2026-12-29T02:34:00+00:00", "closes": "2026-12-29T02:37:00+00:00"}
        start = datetime.fromisoformat(window["opens"]).timestamp()
        self.assertEqual(admit("checks", window, start), start + 180)
        for stage, now in (("audit", start), ("checks", start - 1), ("checks", start + 180)):
            with self.assertRaises(ValueError):
                admit(stage, window, now)
        ref = synthetic()[1][0]
        outcome = dict(**ref, attempts=150, projections=0, updates=36, restored=True)
        require_fallback(outcome, ref)
        for field, value in [("attempts", 149), ("projections", 1), ("updates", 18), ("ids_sha256", ""),
                             ("index", 2), ("restored", False)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                require_fallback({**outcome, field: value}, ref)

    def test_cold_order_and_launch_clock(self):
        from decode_confirm.score import cold_summary

        rows, references = synthetic()
        cases = {(row["index"], row["arm"]): row for row in rows}
        cold = [dict(**cases[key], startup_ns=100, launch_first_ns=100 + cases[key]["first"][0],
                     launch_full_ns=100 + cases[key]["full"][0]) for key in COLD.values()]
        self.assertEqual(len(cold_summary(cold, references)), 4)
        with self.assertRaises(ValueError):
            cold_summary(cold[::-1], references)
        cold[-1]["launch_first_ns"] -= 1
        with self.assertRaises(ValueError):
            cold_summary(cold, references)

    def test_shape_inventory(self):
        shapes = [list(shape) for shape, count in HISTOGRAM.items() for _ in range(count)]
        manifest = {"current": [dict(index=i, shape=shape, prompt_sha256=f"{i:064x}", slots_sha256="b" * 64)
                                for i, shape in zip(IDS, shapes, strict=True)],
                    "prior": [dict(index=i, prompt_sha256=f"{i:064x}", slots_sha256="c" * 64) for i in PRIOR_IDS]}
        self.assertTrue(verify_signatures(manifest)["all_distinct"])
        manifest["current"][0]["shape"] = [113, 8]
        with self.assertRaises(ValueError):
            verify_signatures(manifest)

    def test_controller_chain(self):
        from decode_confirm.host import sleeping

        identity = dict(shell=101, parent=102, child=103, client=104, session="one", command="python job",
                        child_prefix="pool run --session one", client_prefix="cli exec -s one -f")
        ps = ("101 8 101 0.0 S /bin/zsh -lc run\n102 101 101 0.0 S python job\n"
              "103 102 101 0.0 I pool run --session one job\n104 103 101 0.0 S cli exec -s one -f data")
        identity["shell_parent"] = 8
        identity["command_sha256"] = {
            line.split()[0]: hashlib.sha256(line.split(None, 5)[5].encode()).hexdigest() for line in ps.splitlines()
        }
        self.assertEqual(sorted(sleeping(identity, ps)), [101, 102, 103, 104])
        self.assertEqual(sleeping(identity, ""), {})
        for bad in (ps.replace("0.0 S", "1.0 S"), ps.replace("I pool", "R pool"), ps.split("\n", 1)[1],
                    ps.replace("104 103", "104 102"), ps.replace("103 102 101", "103 102 103"),
                    ps.replace("-s one", "-s two"), ps.replace("--session one", "--session two"),
                    ps.replace("python job", "python other"), ps + "\n" + ps):
            with self.assertRaises(ValueError):
                sleeping(identity, bad)

    def test_clock_boundaries_and_route_failure(self):
        import torch
        from decode_confirm import timing

        embed = torch.nn.Identity()
        model = SimpleNamespace(get_input_embeddings=lambda: embed)
        panel = {1: (object(), object())}
        spec = dict(limit=3, pad=0, stopping=["stop"])
        records = []

        def emit(kind, row):
            records.append((kind, row))

        for ids in ([7, 8, 9], [7, 8, 3], [9]):
            ref = timing.signature(ids, [9], spec) | {"index": 1}
            api = SimpleNamespace(updates=18 * (len(ids) - 1), projections=150)

            def generate(*args):
                for _ in range(len(ids) + int(ids[-1] != 9)):
                    embed(torch.zeros(1))
                return torch.tensor([ids]), torch.tensor([len(ids)])

            with patch.object(timing, "greedy_tokens", generate), \
                    patch.object(timing, "implementation", return_value=nullcontext(api)), \
                    patch.object(timing.speech.paired.conv, "threads", return_value=1), \
                    patch.object(timing, "now", side_effect=[(n, n, n) for n in range(1, 24)]):
                timing.measure(model, None, panel, [9], spec, "sme", 1, ref, emit, mirror=0)
                name, row = records[-1]
                self.assertEqual((name, row["first"], row["trim"], row["hook"]), ("row", [3] * 3, [1] * 3, [1] * 3))
                self.assertEqual(row["materialize"], [1] * 3)
                self.assertEqual(len(row["later"]), len(ids) - 1)
                self.assertEqual(row["stop"], None if ids[-1] != 9 else "stop")
                self.assertEqual(row["generation_full"], [len(ids) + int(ids[-1] != 9)] * 3)
                api.projections = 149
                with self.assertRaisesRegex(ValueError, "timed_route"):
                    timing.measure(model, None, panel, [9], spec, "sme", 1, ref, emit, mirror=0)
                self.assertEqual((records[-1][0], records[-1][1]["misses"]), ("route_failure", 1))
            self.assertFalse(embed._forward_pre_hooks)

    def test_decline_restores_kernel_on_failure(self):
        import torch
        from decode_confirm import timing

        project = timing.route._Kernel.project
        fake = object.__new__(timing.route._Kernel)
        api = SimpleNamespace(updates=18, projections=0)
        spec = dict(limit=2, pad=0, stopping=["stop"])
        ref = timing.signature([7, 9], [9], spec) | {"index": 1}
        records = []

        def generate(*args):
            for _ in range(150):
                self.assertIsNone(fake.project(None, None))
            return torch.tensor([[7, 9]]), torch.tensor([2])

        def apply():
            timing.decline(None, None, {1: (None, None)}, [9], spec, ref,
                           lambda key, row: records.append((key, row)))

        with patch.object(timing, "implementation", return_value=nullcontext(api)):
            with patch.object(timing, "greedy_tokens", generate):
                apply()
                self.assertEqual((records[0][0], records[0][1]["attempts"]), ("declined", 150))
                self.assertIs(timing.route._Kernel.project, project)
            with patch.object(timing, "greedy_tokens", side_effect=InterruptedError), self.assertRaises(InterruptedError):
                apply()
        self.assertIs(timing.route._Kernel.project, project)

    def test_registration_and_receipt_pins(self):
        from decode_confirm.registration import read_pin

        payload = b'{"phase":"audit"}'
        pin = hashlib.sha256(payload).hexdigest()
        with patch.object(Path, "read_bytes", return_value=payload):
            self.assertEqual(read_pin("synthetic", pin), {"phase": "audit"})
            with self.assertRaisesRegex(ValueError, "digest_synthetic"):
                read_pin("synthetic", "0" * 64)
        with patch.object(Path, "read_bytes", return_value=payload + b" "):
            with self.assertRaisesRegex(ValueError, "digest_synthetic"):
                read_pin("synthetic", pin)

    def test_audit_details(self):
        from decode_confirm.verify import audit_row

        shapes = [[1024, 512, 12], [1024, 2048, 18], [1024, 3584, 48], [1024, 4096, 6],
                  [1024, 6144, 18], [2048, 1024, 24], [3584, 1024, 24]]
        op = "aten.linear.default"
        spec = dict(dispatch_operator=op, audit={"raw_projections": 150}, micro={"shapes": shapes},
                    validation_order={"shapes": {1: [114, 9]}})
        dispatch = dict(rows=114, steps=4, heads=4, unique=150, prefill=150, cached=450, shapes=shapes,
                        dense_operator=op, head_operator=op)
        common = dict(ids_sha256="0" * 64, updates=54, raw_bytes=2 * 114 * sum(n * count for _, n, count in shapes),
                      positions_per_axis=4, checkpoints=[0, 2, 3], embedding_bytes=117 * 2048,
                      position_bytes=117 * 32, prefix_bytes=9 * 4096, prefix_sha256="1" * 64, logit_cache_bytes=500)
        arms = dict(d15=dict(common, projections=0), sme=dict(common, projections=150))
        row = dict(index=1, shape=[114, 9], steps=4, projections=150, dispatch=dispatch, arms=arms,
                   ids_sha256="0" * 64)
        audit_row(row, spec)
        for field in list(common) + ["projections"]:
            altered = deepcopy(row)
            altered["arms"]["sme"][field] = -1
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_row(altered, spec)
        row["dispatch"]["cached"] -= 1
        with self.assertRaisesRegex(ValueError, "dispatch_evidence"):
            audit_row(row, spec)

    def test_prior_overlap_sensitivity_and_later_cost(self):
        rows, references = synthetic()
        unique = dict(all_distinct=False, first_new_ids=list(IDS[1:]))
        for row in rows:
            if row["arm"] == "sme":
                row["later"][-1] = [5] * 3
                for key in ("generation_full", "full"):
                    row[key] = [v + 1 for v in row[key]]
        report = analyze(rows, references, unique)
        self.assertFalse(report["warm_passed"])
        for sweep in report["sweeps"]:
            self.assertTrue(sweep["mandatory"]["first_p95"])
            self.assertFalse(sweep["mandatory"]["later_p95"])
            self.assertEqual(sweep["later_slower"], 42)
            self.assertEqual(sweep["sme_vs_d15"]["later_wall_p95"], {"delta_ns": 1, "ratio": 1.25})
            self.assertEqual(sweep["first_new_only"]["later_slower"], 41)
            self.assertEqual(sweep["sme"]["later"]["wall"]["n"], 84)

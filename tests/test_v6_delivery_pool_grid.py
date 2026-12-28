import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import v6_delivery_pool as pool
from scripts import v6_delivery_pool_grid as grid


class FullGrid(unittest.TestCase):
    def test_no_target_access(self):
        case = {"audio": [28, 9, 2], "text": [28, 2], "answers": [[1, 2], [4, 5]]}
        jobs, ids = grid.cross_product([case, case])
        self.assertEqual(5, len(jobs))
        self.assertEqual(2, len(ids))
        self.assertEqual(ids[0], ids[1])
        for i, k in enumerate(ids[0]):
            self.assertEqual(jobs[k]["weights"], np.eye(5)[i].tolist())
            self.assertEqual(jobs[k]["study"], "requested")
            self.assertEqual(jobs[k]["answers"], case["answers"])
        self.assertEqual(
            len(grid.cross_product([case, case | {"answers": case["answers"][::-1]}])[0]), 10
        )

    def test_interrupted_wins_over_later_observation(self):
        failed = {"failure": "interrupted"}
        a = {"f": failed, "a": {"tokens": [1]}}
        b = {"f": {"tokens": [2]}, "b": {"tokens": [3]}}
        inherited, source = grid.reuse({"a": 1, "b": 1, "f": 1, "q": 1}, a, b)
        self.assertEqual(inherited, {"f": failed, "a": a["a"], "b": b["b"]})
        self.assertEqual(source, {"a": "predictions", "b": "requested", "f": "predictions"})
        self.assertIn("f", a)

    def test_selection_independent_of_partner_voice(self):
        p = np.tile(np.eye(5)[[3, 1]], (220, 1))
        table = [[str(i * 5 + k) for k in range(5)] for i in range(220)]
        post = {name: p.copy() for name in pool.ORDER}
        ids = grid.select(table, post)
        self.assertEqual(len(ids), 440)
        self.assertEqual(set(ids[0].values()), {"3"})
        self.assertEqual(set(ids[-1].values()), {"1096"})
        post[pool.ORDER[3]][0] = np.eye(5)[0]
        altered = grid.select(table, post)
        self.assertEqual(ids[1:], altered[1:])
        self.assertEqual(altered[0][pool.ORDER[3]], "0")
        with self.assertRaises(ValueError):
            grid.select(table[:-1], post)
        with self.assertRaises(ValueError):
            grid.select([["x"] * 5] * 220, post)

    def test_resume_retains_missed_job_and_never_replays_claims(self):
        jobs, ids = grid.cross_product(
            [{"audio": [28, 9, 2], "text": [28, 2], "answers": [[1, 2], [4, 5]]}]
        )
        stamp = {"stops": [2], "new": 3}
        head, mid, *remaining = ids[0]
        original = {head: {"failure": "interrupted"}, mid: {"tokens": [1]}}
        with tempfile.TemporaryDirectory() as where, patch.object(grid.infer, "validate"):
            tmp = Path(where)
            (tmp / (remaining[0] + ".start")).write_text(grid.infer.key(stamp))
            attempts = []

            def run(case):
                attempts.append(grid.infer.key(case))
                return {"tokens": [len(attempts)]}

            results = grid.pending(tmp, stamp, jobs, original, run, 5)
            self.assertEqual(attempts, remaining[1:])
            self.assertEqual(results[remaining[0]], {"failure": "interrupted"})
            self.assertEqual(results[head], {"failure": "interrupted"})
            self.assertEqual(grid.pending(tmp, stamp, jobs, original, None), results)
            with self.assertRaises(ValueError):
                grid.pending(tmp, stamp | {"bad": True}, jobs, original, run)
            (tmp / (mid + ".start")).write_text("bad")
            with self.assertRaises(ValueError):
                grid.pending(tmp, stamp, jobs, original, run)
            self.assertEqual(attempts, remaining[1:])

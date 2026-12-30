from unittest import TestCase

import numpy as np

from scripts import v6_evidence_gate_run as run


class ArchiveTests(TestCase):
    def test_panel_times_do_not_cross_interventions_or_histories(self):
        panels = {"p45": ["a", "b"], "p46": ["c"]}
        groups = {}
        expected = {}
        for index, key in enumerate(run.TREATMENTS):
            for j, (name, priors) in enumerate(panels.items()):
                value = 100 + 100 * index + j
                _, shape = run.capture.layout(name, len(priors))["timing_ns"]
                groups[f"{key}__{name}"] = {"timing_ns": np.full(shape, value)}
                expected[key, name] = value
        summary = run.summary(run.legacy._pack(groups), panels)
        for (key, name), value in expected.items():
            row = summary[key][name]
            self.assertEqual(row["ns"]["span"]["complete"]["p50"], value)
            self.assertEqual(row["rows"], len(panels[name]))

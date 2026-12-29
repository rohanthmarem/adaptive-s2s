from __future__ import annotations

import unittest
from unittest.mock import patch

from scripts import policy_ami_yeah_export as export


def successful(stage):
    cap, seconds, launch = export.LIMITS[stage]
    return {"id": export.NAME, "stage": stage, "freeze": "pin", "sources": {"model": "model_pin"},
            "ok": True, "cap_mib": cap, "minimum_launch_gib": launch, "active_gib": 7, "minimum_gib": 7.2,
            "peak_mib": cap - 10, "stable_seconds": 5, "pressure": 1, "growth_mib": 0, "swapouts": 0, "scans": 3,
            "from": 1, "until": 1 + seconds, "host_states": [{"helpers": 5, "groups": []}],
            "result": {"labels_opened": [], "complete": True}}


class Registration(unittest.TestCase):
    def test_unblinded_changed_source_or_bad_admission_cannot_advance(self):
        prior = successful("inventory")
        current = successful("probe")
        export.verified(prior, current)
        for change in ({"freeze": "other"}, {"sources": {}}, {"ok": False}, {"pressure": 2},
                       {"peak_mib": prior["cap_mib"]}, {"growth_mib": 0.1}, {"swapouts": 1},
                       {"host_states": [{"helpers": 5, "groups": [123]}]}, {"stable_seconds": 4.9},
                       {"minimum_gib": 6.9}, {"stop": "deadline"}, {"result": {"labels_opened": ["fit"]}}):
            with self.assertRaises(ValueError):
                export.verified(prior | change, current)

    def test_inventory_cannot_skip_directional_signoff_or_synthetic_checks(self):
        with self.assertRaises(ValueError):
            export.verified(successful("checks"), successful("inventory"))
        rows = successful("accept")
        with self.assertRaises(ValueError):
            export.verified(rows, successful("inventory"))
        rows["result"].update(accepted=True)
        export.verified(rows, successful("inventory"))

    def test_reject_unknown_or_incomplete_stages_except_explicit_valid_prefix(self):
        earlier = successful("stem")
        with self.assertRaises(ValueError):
            export.verified(earlier, successful("stem"))
        earlier["result"].update(complete=False)
        with self.assertRaises(ValueError):
            export.verified(earlier, successful("context"))
        with self.assertRaises(ValueError):
            export.verified(earlier, successful("stem"))
        earlier["result"].update(count=4, shards=7, head="e" * 64)
        export.verified(earlier, successful("stem"))
        with self.assertRaises(ValueError):
            export.verified(successful("stem"), successful("oracle"))

    def test_skip_forbidden_preload(self):
        for name in ("numpy", "torch", "mlx", "onnxruntime", "transformers"):
            with self.assertRaises(ValueError):
                export.clean({name})
        export.clean({"json"})

    def test_gpu_hidden_before_synthetic_model_access(self):
        with patch.dict(export.os.environ, {"CUDA_VISIBLE_DEVICES": "all"}):
            export.environment()
            self.assertEqual(export.os.environ["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(export.os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(export.os.environ["TRANSFORMERS_OFFLINE"], "1")

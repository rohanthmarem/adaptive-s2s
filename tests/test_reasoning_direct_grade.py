import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_direct_data import MANIFEST
from reasoning_direct_grade import attach, labels, make_packet, ratings_template, validate
from reasoning_direct_inputs import build
from reasoning_direct_metrics import (
    aggregate, bootstrap, canonical, distance, exact_discordance, hearing, pairs, summary, target,
)
from reasoning_direct_store import Study, file_hash, rank
from test_reasoning_direct import ToyVocabulary
from test_reasoning_direct_records import answer


def fixture():
    refs = {
        "u": {"question": "What time do I leave?", "gold": "2:45"},
        "v": {"question": "What's the number now?", "gold": "24"},
    }
    selected = [{"id": k, "family": k, "reader": k} for k in refs]
    data = {(k, view): "Which answer is correct?" for k in refs for view in ("raw", "prefix", "script")}
    outputs = []
    for row in build(data, ToyVocabulary()):
        result = answer(row)
        result["text"] = "2:45." if row["clip"] == "u" else "24"
        if row["arm"] == "blocked" and row["view"] == "raw":
            result["text"] = "I'm not sure."
        if row["view"] == "prefix":
            result["text"] = "Early guess." if row["arm"] == "native" else "Can you finish?"
        outputs.append(row | {"status": "ok", "wall_s": 1.0, "result": result})
    packet = make_packet(refs, outputs, data, "dev")
    ratings = ratings_template(packet)
    for key, task in packet["answers"].items():
        ratings["answers"][key] = "abstention" if task["reply"].startswith("I") else "correct"
    for key, task in packet["prefix"].items():
        ratings["prefix"][key] = (
            "definite_answer" if task["reply"].startswith("Early") else "clarification_or_abstention"
        )
    for key in packet["hearing"]:
        ratings["hearing"][key] = {"recording": "unchecked", "errors": ["other"]}
    sufficiency = {rank("prefix", k)[:12]: "insufficient" for k in refs}
    return outputs, selected, packet, ratings, sufficiency


class BlindGrading(unittest.TestCase):
    def test_only_committed_selected_references_are_projected(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Study(Path(directory) / "private", Path(directory) / "public")
            escrow = study.root / "escrow" / MANIFEST
            escrow.parent.mkdir(parents=True)
            item = {"audio_path": "audio/a.wav", "question": "Which day?", "gold_answer": "Saturday"}
            hidden = {"audio_path": "audio/b.wav"}
            escrow.write_text(json.dumps(item) + "\n" + json.dumps(hidden))
            study.seal("questions", [], {"manifest_sha256": file_hash(escrow)})
            study.seal("dev_predictions", [], {})
            key = rank("clip", item["audio_path"])
            with patch("reasoning_direct_grade.committed", side_effect=ValueError):
                with self.assertRaises(ValueError):
                    labels(study, "dev", [{"id": key}])
            with patch("reasoning_direct_grade.committed"):
                result = labels(study, "dev", [{"id": key}])
            self.assertEqual(result, {key: {"question": "Which day?", "gold": "Saturday"}})

    def test_pack_is_arm_blind_and_collapses_identical_replies(self):
        outputs, _, packet, ratings, _ = fixture()
        self.assertEqual(len(outputs), 24)
        self.assertEqual(len(packet["answers"]), 4)
        self.assertEqual(len(packet["prefix"]), 4)
        for section, fields in (("answers", {"reply", "question"}), ("prefix", {"reply", "heard"})):
            for task in packet[section].values():
                self.assertEqual(set(task), fields)
        validate(packet, ratings)
        with self.assertRaises(ValueError):
            validate(packet, ratings | {"answers": {}})
        with self.assertRaises(ValueError):
            validate(packet, ratings | {"packet_sha256": "stale"})

    def test_empty_and_capped_remain_in_denominator(self):
        outputs, selected, packet, ratings, suffix = fixture()
        joined = attach(outputs, selected, packet, ratings, suffix)
        completed = joined[0]
        incomplete = completed | {"grade": "capped", "status": "capped", "exact": False,
                                  "result": completed["result"] | {"generated": 192, "text": ""}}
        absent = completed | {"grade": "empty", "status": "empty", "exact": False, "result": None}
        result = aggregate([completed, incomplete, absent])
        self.assertEqual(result["scheduled"], 3)
        self.assertEqual(result["by_56"], {"complete": 1, "correct": 1})
        self.assertEqual(result["accuracy"], 1/3)
        self.assertEqual(result["conditional_accuracy"], 1.0)
        self.assertEqual(result["cap_fraction"], 1/3)
        self.assertEqual(result["dispatch_s"]["n"], 3)

    @patch("reasoning_direct_metrics.bootstrap", return_value=[0, 1])
    def test_end_to_end_arms_and_unsupported_prefixes(self, _):
        data = fixture()
        joined = attach(*data)
        result = summary(joined, "dev")
        contrast = result["raw"]["paired"]["native_minus_blocked"]
        self.assertEqual(contrast["wins"], 2)
        self.assertEqual(contrast["losses"], 0)
        self.assertEqual(contrast["delta"], 1)
        self.assertEqual(contrast["unconditional_net_on_left_private"], 2)
        self.assertEqual(result["script_minus_raw"]["blocked"]["wins"], 2)
        self.assertEqual(result["raw"]["arms"]["native"]["normalized_exact"], 2)
        self.assertEqual(result["prefix"]["native"]["unsupported"], 2)
        self.assertEqual(result["prefix"]["brief"]["unsupported"], 0)
        self.assertFalse(target(contrast, result["prefix"])["unsupported_no_worse"])
        self.assertFalse(target(contrast, result["prefix"])["full_panel"])

    def test_exact_does_not_erase_unit_or_negation(self):
        self.assertEqual(canonical("  THIRTY   minutes. "), "thirty minutes")
        self.assertNotEqual(canonical("20 days"), canonical("20 hours"))
        self.assertNotEqual(canonical("Yes"), canonical("Yes, but no."))
        self.assertNotEqual(canonical("-4.0"), canonical("4.0"))
        self.assertEqual(distance(["do", "not", "go"], ["do", "go"]), 1)
        scores = hearing({"a": {"script": "do not go", "heard": "do go"}},
                         {"a": {"errors": ["negation"], "recording": "unchecked"}})
        self.assertEqual(scores["word_error_rate_vs_script"], 1/3)

    def test_paired_inference_requires_independent_families(self):
        joined = attach(*fixture())
        raw = {r["clip"]: r for r in joined if r["arm"] == "native" and r["view"] == "raw"}
        with self.assertRaises(ValueError):
            pairs(raw, {}, interval=False)
        repeated = {key: row | {"family": "reused"} for key, row in raw.items()}
        with self.assertRaises(ValueError):
            pairs(repeated, repeated, interval=False)
        self.assertEqual(exact_discordance(4, 0), 0.125)
        self.assertEqual(exact_discordance(0, 0), 1.0)
        self.assertEqual(bootstrap([[1], [-1]]), [0.0, 0.0])

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from decode_live_asr_gamma import hcrc


class IndependentChecks(unittest.TestCase):
    def test_forbidden_quad_rejected_before_any_read(self):
        with (
            patch.object(hcrc, "xml") as xml,
            patch.object(hcrc.files, "audio_path") as audio,
        ):
            for d in ("q3ec1", "q7nc8", "q10ec2", "q2ec2/../q3ec4"):
                with self.assertRaises(ValueError):
                    hcrc.events(None, d, None)
                with self.assertRaises(ValueError):
                    hcrc.pcm({"meeting": d})
            audio.assert_not_called()
            xml.assert_not_called()

    def test_allowed_xml_only_silence_and_breath_are_not_word_references(self):
        def safe_xml(z, key):
            if not key.startswith("timed-units/q2ec2.") or not key.endswith(".timed-units.xml"):
                raise AssertionError("Disallowed data access")
            if ".g." in key:
                return []
            return ElementTree.fromstring(
                '<units><tu start="0" end=".05">we</tu><noi start=".05" end=".06"/>'
                '<sil start=".06" end=".07"/><tu start="0.07" end="0.2">are</tu>'
                '<tu start="0.2" end="0.4">two words</tu></units>'
            )

        with patch.object(hcrc, "xml", side_effect=safe_xml):
            got = hcrc.events(None, "q2ec2", {"speaker": {"g": "A", "f": "B"}})
        self.assertEqual(got, [(0, 800, "B", "we"), (1120, 3200, "B", "are"), (3200, 6400, "B", "")])

    def test_six_permitted_quads_balanced_five_clusters_no_test_or_reference_text(self):
        meta = hcrc.ami.read(hcrc.DATA)
        self.assertEqual(meta["clusters"], 5)
        self.assertEqual(meta["demographic_groups"], 47)
        self.assertEqual(meta["all"]["actors"], 48)
        self.assertEqual(meta["known_gamma_source_matches"], 0)
        self.assertEqual(meta["gamma20_clip_matches"], 0)
        rows = meta["rows"]
        self.assertEqual(Counter(r["meeting"][1] for r in rows), {str(i): 24 for i in hcrc.QUADS})
        for r in rows:
            self.assertEqual(set(r), {"id", "kind", "team", "start", "stop", "meeting", "channel", "pcm"})
            self.assertIn(hcrc.permitted(r["meeting"]), ("train", "dev"))
            if r["meeting"][1] in "24":
                self.assertEqual(r["team"], "q24")
            self.assertEqual((r["start"] % 4, r["stop"] % 4), (0, 0))
        self.assertNotIn("q6ec2", {r["meeting"] for r in rows})
        self.assertEqual(len({r["pcm"] for r in rows}), 144)

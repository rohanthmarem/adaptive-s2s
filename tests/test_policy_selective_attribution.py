import unittest

from scripts import policy_selective_attribution as audit


class AttributionTest(unittest.TestCase):
    def test_no_inference_of_reader_identity_from_filenames_or_folders(self):
        data = (
            b'[{"file_path":"a/test.wav","file_name":"test.wav"},'
            b'{"file_path":"b/other.wav","file_name":"other.wav"}]'
        )
        self.assertEqual(audit.reader_evidence(data), {
            "rows": 2, "explicit_reader_fields": 0,
            "distinct_parent_directories": 2, "filename_matches": 2,
        })

    def test_ungraded_items_are_not_deferrals(self):
        result = audit.costs([("C", "N"), ("W", "Q"), ("W", "F"), ("X", "S"), ("Q", "C"), ("N", "S")])
        self.assertEqual(result["eligible_pairs"], 4)
        self.assertEqual(result["new_deferral_by_prior_outcome"], {"C": 1, "W": 1})
        self.assertEqual(result["former_deferral_by_current_outcome"], {"C": 1})
        self.assertEqual(result["prior_wrong_outcomes"], {"Q": 1})

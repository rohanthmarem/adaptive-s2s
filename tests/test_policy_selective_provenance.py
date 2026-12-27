import unittest

from scripts.policy_selective_provenance import check


class PairingTest(unittest.TestCase):
    def test_constant_path_and_no_shift_preserve_id_join(self):
        google = [
            ("one", "one_x", "folder/one_x", None), ("two", "two_y", "folder/two_y", "digest"),
            ("three", "three_z", "folder/three_z", None),
        ]
        whisper = [(key, filename, google[-1][2], question) for key, filename, _, question in google]
        result = check(whisper, google)
        self.assertEqual(result["whisper_distinct_paths"], 1)
        self.assertEqual(result["all"]["same_id_and_file_name"], 3)
        self.assertEqual(result["all"]["different_literal_path_id"], 2)
        self.assertEqual(result["selected"]["selected_equal_question_digest"], 1)
        self.assertEqual(result["selected"]["shift_-1_different_id"], 1)
        self.assertEqual(result["selected"]["shift_1_different_id"], 1)

    def test_mismatched_question_is_separate_from_filename_disagreement(self):
        a = [("one", "one_x", "file", "hash")]
        b = [("one", "one_x", "file", "other")]
        result = check(a, b)["selected"]
        self.assertEqual(result["selected_equal_question_digest"], 0)
        self.assertEqual(result["same_id_and_file_name"], 1)

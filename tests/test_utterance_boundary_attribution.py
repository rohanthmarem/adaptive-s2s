import unittest

from scripts.utterance_boundary.attribution import reason


class TestAttribution(unittest.TestCase):
    def test_context_resets_at_preceding_kept_gap(self):
        prefix = "All done. Call Dr."
        self.assertEqual(reason(prefix + " Jones.", len(prefix)), ("prefix", False))

    def test_enclosure_precedence_does_not_hide_secondary_veto(self):
        for prefix, overlap in (('He said "Why?', False), ('He said "Dr.', True)):
            self.assertEqual(reason(prefix + ' Jones answered."', len(prefix)), ("double_quote", overlap))

    def test_numeric_adjacency(self):
        prefix = "It ended in 2018."
        self.assertEqual(reason(prefix + " 2019 was different.", len(prefix)), ("adjacent_numbers", False))

    def test_a_kept_break_cannot_be_explained_as_a_veto(self):
        with self.assertRaises(ValueError):
            reason("Please stop. I will.", len("Please stop."))

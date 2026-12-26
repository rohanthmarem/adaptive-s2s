import json
import unittest
from statistics import fmean

from scripts.stress_understanding import WordNet, compare
from scripts.stress_understanding_audit import credit
from scripts.stress_understanding_eval import rounded
from scripts.stress_understanding_lm import EXPERIMENTS, FACTS
from scripts.stress_understanding_source import WORK, resource


def factual_controls(db):
    no_cue = []
    marked = []
    spoiled = []
    pairs = []
    for first, second, option, alternative in FACTS:
        items = []
        for label, text in enumerate((first, second)):
            words = text.split()
            a = compare(words, (option, alternative), db)
            b = compare(words, (alternative, option), db)
            original = credit(a.choose(), b.choose(), label)
            values = [credit(a.choose((i,)), b.choose((i,)), label) for i in range(len(words))]
            no_cue.append(original)
            marked.extend(values)
            items.append((original == 1, min(values) == 1))
            spoiled.append(original == 1 and min(values) < 1)
        pairs.append(items)
    return rounded(
        {
            "pairs": len(pairs),
            "utterances": len(no_cue),
            "marked_positions": len(marked),
            "no_cue_accuracy": fmean(no_cue),
            "marked_accuracy": fmean(marked),
            "baseline_both_orders": no_cue.count(1),
            "spoiled_at_any_position": sum(spoiled),
            "both_polarities_without_cues": sum(all(a for a, _ in pair) for pair in pairs),
            "both_polarities_all_positions_and_orders": sum(all(a and b for a, b in pair) for pair in pairs),
        }
    )


@unittest.skipUnless((WORK / "download/english-wordnet-2025.zip").exists(), "Optional dictionary unavailable")
class FactualControls(unittest.TestCase):
    def test_identical_control_panel_as_language_model(self):
        report = factual_controls(WordNet(resource("english-wordnet-2025.zip")))
        self.assertEqual(report, json.loads((EXPERIMENTS / "stress_facts.json").read_text()))

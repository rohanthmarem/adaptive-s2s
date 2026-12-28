import unittest

from scripts import reasoning_binding_wire as wire
from scripts import reasoning_links_wire as rules


class Counterfactual(unittest.TestCase):
    def test_reject_extra_word_in_same_word_reversal(self):
        shape = dict(worlds=1, inverse=1, same=0, partial=0, invalid=0, override=0, rows=8, unique=4)
        plan = {"families": ["order"], "splits": {"train": shape}}
        rows, keys = [], []
        for variant, verb in enumerate(("explain", "tell")):
            for rule, (first, second) in enumerate((("fast", "slow"), ("slow", "fast"))):
                history = f"{first} {verb} {second} ask"
                for cue in (-1, 1):
                    ident = wire.pin([variant, rule, cue])[:32]
                    rows.append(dict(id=ident, cue=cue, facts="F", user="U", history=history))
                    expected = wire.SLOTS[rule if cue == 1 else 1 - rule]
                    keys.append(dict(id=ident, group="b" * 32, family="order", kind="inverse",
                                     variant=variant, rule=rule, expected=expected))
        rules.split_key(rows, keys, "train", plan)
        changed = [r | {"history": r["history"] + " please"} if i < 2 else r for i, r in enumerate(rows)]
        with self.assertRaisesRegex(wire.Rejected, "reversal_vocabulary"):
            rules.split_key(changed, keys, "train", plan)

import unittest
from unittest.mock import patch

import torch

from scripts.v6_tone_prefix import OPENING, PrefixEvaluator

if __package__:
    from . import test_v6_tone_fusion as previous
else:
    import test_v6_tone_fusion as previous


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.ref = previous.FusionTests()
        self.ref.setUp()

    def subject(self, n=2, chunk=3):
        ref = self.ref
        return PrefixEvaluator(
            ref.lm,
            ref.attention,
            ref.readout,
            ref.support,
            stops=previous.STOPS,
            cap=5,
            opening=n,
            chunk=chunk,
        )

    def test_teacher_window_is_relative_to_first_prediction(self):
        q = self.ref.prompt
        target = self.ref.targets
        for order in ([1, 0, 3, 2], [0, 1, 2, 3]):
            older = self.ref.evaluator().score(q, target[order])
            new = self.subject().score(q, target[order])
            self.assertFalse(torch.equal(older["fusion"][..., 2:], older["p40"][..., 2:]))
            for arm, scores in new.items():
                self.assertTrue(torch.equal(scores[..., :2], older[arm][..., :2]))
                self.assertTrue(torch.equal(scores[..., 2:], older["p40"][..., 2:]))

    def test_bypass_does_not_rewind_any_history(self):
        q = self.ref.prompt
        for n in (1, 2, 5):
            subject = self.subject(n)
            for arm, actual in subject.greedy(q).items():
                ids = q[:2].repeat(4, 1)
                expected = torch.full_like(actual, -1)
                done = torch.zeros(4, dtype=torch.bool)
                for position in range(5):
                    head = arm if position < n else "p40"
                    token = self.ref.reference(ids, head)[:, -1].argmax(-1)
                    expected[~done, position] = token[~done]
                    done |= torch.isin(token, torch.tensor(previous.STOPS))
                    ids = torch.cat((ids, token[:, None]), dim=1)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(subject.greedy(q)[arm], expected))

    def test_readout_calls_end_after_opening(self):
        evaluator = self.subject(2, chunk=64)
        with patch.object(evaluator, "_bias", wraps=evaluator._bias) as bias:
            actual = evaluator.greedy(self.ref.prompt)
            self.assertEqual(bias.call_count, 2)
        old = self.ref.evaluator(chunk=64).greedy(self.ref.prompt)
        for arm in old:
            self.assertTrue(torch.equal(actual[arm][:, :2], old[arm][:, :2]))
        self.assertTrue(torch.equal(actual["p40"], old["p40"]))

    def test_same_state_changes_projection_at_the_boundary(self):
        evaluator = self.subject()
        ids = self.ref.prompt[:2].expand(12, -1)
        out = evaluator.decode(inputs_embeds=evaluator.embed(ids), use_cache=False)
        state = out.last_hidden_state[:, -1]
        early = evaluator._tokens(1, state, [])
        late = evaluator._tokens(2, state, [])
        self.assertFalse(torch.equal(early, late))
        self.assertTrue(torch.equal(late, self.ref.lm.head(state).argmax(-1)))
        self.assertTrue(torch.equal(early[8:], late[8:]))

    def test_reject_invalid_limit(self):
        self.assertEqual(OPENING, 32)
        for n in (True, 0, 6, 2.5):
            with self.assertRaises(ValueError):
                self.subject(n)

import unittest
from unittest.mock import Mock

from scripts import policy_grounded_tokens as loader
from scripts.policy_grounded_author import ContractError


class SupplementTests(unittest.TestCase):
    def test_existing_and_missing_tokens_share_the_registered_ids(self):
        vocab = {"a": 3}
        tokenizer = Mock()
        tokenizer.token_to_id.side_effect = vocab.get

        def add(tokens):
            self.assertEqual(len(tokens), 1)
            self.assertEqual(tokens[0], {"content": "b", "special": True})
            vocab["b"] = 4

        tokenizer.add_tokens.side_effect = add
        table = {"4": {"content": "b", "special": True}, "3": {"content": "a", "special": False}}
        loader.supplement(tokenizer, table, dict)
        tokenizer.add_tokens.assert_called_once()
        self.assertEqual(vocab, {"a": 3, "b": 4})

    def test_rejects_wrong_existing_id(self):
        tokenizer = Mock()
        tokenizer.token_to_id.return_value = 9
        with self.assertRaises(ContractError):
            loader.supplement(tokenizer, {"3": {"content": "a"}}, dict)
        tokenizer.add_tokens.assert_not_called()

    def test_rejects_incorrect_allocation(self):
        tokenizer = Mock()
        tokenizer.token_to_id.side_effect = [None, 5]
        with self.assertRaises(ContractError):
            loader.supplement(tokenizer, {"4": {"content": "a"}}, dict)

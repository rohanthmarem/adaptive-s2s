import unittest
from unittest.mock import Mock, patch

from inkling_duplex.context_window import WindowedInkling, fit_window
from inkling_duplex.llm import END, MODEL, TEXT, USER, Inkling, Turn, render_header, render_prompt


class ContextWindow(unittest.TestCase):
    def setUp(self):
        self.system = "Speak naturally."
        self.first = [Turn("user", "one"), Turn("assistant", "a rather long first answer")]
        self.second = [Turn("user", "two"), Turn("assistant", "b")]
        self.last = Turn("user", "Which?", '"Which?" urgency=high evidence=good')
        self.prompt = render_prompt(self.system, self.first + self.second + [self.last])

    def test_short_input_skips_server_call(self):
        count = Mock(side_effect=AssertionError)
        self.assertEqual(fit_window(self.prompt, len(self.prompt), count), self.prompt)
        count.assert_not_called()

    def test_exact_token_limit_without_deletions(self):
        self.assertEqual(fit_window(self.prompt, 50, lambda text: 50), self.prompt)

    def test_preserves_current_cues_and_removes_only_oldest_pair(self):
        goal = render_prompt(self.system, self.second + [self.last])
        self.assertEqual(fit_window(self.prompt, len(goal), len), goal)
        self.assertEqual(
            fit_window(self.prompt, len(goal) - 1, len), render_prompt(self.system, [self.last])
        )

    def test_one_long_user_turn_fails_visibly(self):
        goal = render_prompt(self.system, [self.last])
        for prompt in [self.prompt, goal, "x" * 1000]:
            with self.subTest(prompt=prompt), self.assertRaisesRegex(ValueError, "context"):
                fit_window(prompt, len(goal) - 1, len)

    def test_multibyte_inputs_need_token_count(self):
        text = render_prompt(self.system, [Turn("user", "가나다")])
        count = Mock(return_value=len(text) - 2)
        self.assertEqual(fit_window(text, len(text), count), text)
        count.assert_called_once_with(text)

    def test_prefix_keeps_pending_user_and_history_after_cancel(self):
        body = render_header(self.system)
        start = USER + TEXT
        first = start + "one" + END + MODEL + TEXT + "aborted" + END
        tail = start + "two" + END + MODEL + TEXT + END + start
        self.assertEqual(fit_window(body + first + tail, len(body + tail), len), body + tail)

    def test_streaming_and_warmup_both_leave_reply_space(self):
        turns = self.first + self.second
        expected = render_prompt(self.system, self.second + [Turn("user", "yes")])
        limit = len(expected) + 56 + 2
        with patch("inkling_duplex.llm.httpx.Client"):
            client = WindowedInkling(context=limit, max_tokens=56, append_prefill=True)
        client.tokenize = list
        with patch.object(Inkling, "stream", return_value=iter(["hello"])) as send:
            text = render_prompt(self.system, turns + [Turn("user", "yes")])
            self.assertEqual(list(client.stream(text, cache_prompt=False)), ["hello"])
            self.assertEqual(send.call_args.args[0], expected)
            self.assertFalse(send.call_args.kwargs["cache_prompt"])
        with patch.object(Inkling, "prime_prefix", return_value=1) as send:
            self.assertEqual(client.prime(self.system, turns=turns), 1)
            self.assertEqual(send.call_args.args[0], expected.split("yes")[0])

    def test_bad_context_rejected_before_client_creation(self):
        with patch("inkling_duplex.llm.httpx.Client") as connect:
            with self.assertRaises(ValueError):
                WindowedInkling(context=58, max_tokens=56)
            connect.assert_not_called()

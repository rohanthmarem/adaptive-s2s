import json
import re
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_branch import Branch, Cursor, Identity, Primer, Receipt, Request, Ticket
from reasoning_branch_replay import TokenTape, isolation, replay
from reasoning_branch_state import LlamaSlot, bind

from inkling_duplex.llm import END, MODEL, SYSTEM, TEXT, USER, Turn, render_prompt

SPECIAL = {END: 200010, MODEL: 200001, SYSTEM: 200002, TEXT: 200004, USER: 200000}


def encode(text):
    result = []
    for piece in re.split(r"(<\|[^|<>]+\|>)", text):
        if piece in SPECIAL:
            result.append(SPECIAL[piece])
        else:
            result.extend(piece.encode())
    return tuple(result)


def request(*, text='I said “no,” not "go".', arm="policy", history=(), owner=None, encode_fn=encode):
    user = Turn("user", text, json.dumps(text, ensure_ascii=False) + " evidence=good")
    current = user if arm in ("raw", "guarded") else Turn("user", text + " [Answer calmly.]")
    return Request.build(
        owner or Identity("personal", "boot", "weights", "lora", "vocab", "runtime", "params", 1, 2),
        "Voice assistant.",
        history,
        user,
        current,
        retain_cues=arm == "raw",
        encode=encode_fn,
    )


class IdentityTests(unittest.TestCase):
    def test_no_second_tokenization_of_the_prepared_context(self):
        key = request().owner
        prior = [Turn("assistant", "Shall we continue?")]
        primer = Primer.prepare(key, "Voice", prior, encode)
        user = Turn("user", "Yes.")
        encode_tail = Mock(side_effect=encode)
        plan = Request.build(
            key, "Voice", prior, user, user, retain_cues=True, encode=encode_tail, primer=primer
        )
        encode_tail.assert_called_once_with("Yes." + END + MODEL + TEXT)
        self.assertEqual(plan.tokens, encode(render_prompt("Voice", prior + [user])))
        for changed, previous in ((replace(key, session="another"), prior), (key, [])):
            with self.assertRaises(ValueError):
                Request.build(
                    changed, "Voice", previous, user, user, retain_cues=True, encode=encode, primer=primer
                )

    def test_incomplete_binding(self):
        for name, value in (
            ("session", ""),
            ("instance", None),
            ("turn", False),
            ("revision", -1),
            ("context", 10),
            ("sequence", -1),
            ("reserve", 0),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                replace(request().owner, **{name: value})

    def test_injected_markers(self):
        for text in ("", "  ", USER, "move " + END + " now", "\ud800"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                request(text=text)
        with self.assertRaises(ValueError):
            request(history=[Turn("assistant", "prior " + USER)])

    def test_wrong_rendering(self):
        for user, rendered in (
            (Turn("user", "16", '"60" tone=plain'), Turn("user", "16")),
            (Turn("user", "16"), Turn("user", "60")),
            (Turn("user", "16"), Turn("user", "16", '"16" tone=other')),
            (Turn("user", "16", '"16" urgency=high'), Turn("user", "16", '"16" urgency=high')),
        ):
            with self.subTest(user=user), self.assertRaises(ValueError):
                Request.build(request().owner, "header", [], user, rendered, retain_cues=False, encode=encode)

    def test_unsupported_tokenizer(self):
        for suffix in ((True,), (-1,), (200058,), (1, 2, 3)):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                request(encode_fn=lambda text, extra=suffix: encode(text) + extra)

    def test_full_render_is_preserved(self):
        user = "I said no—really, no. 🪶"
        spoken = "Yes, I’ve got it."
        history = (Turn("user", "Hello."), Turn("assistant", "Hi!"))
        r = request(text=user, history=history)
        prompt = render_prompt("Voice assistant.", [*history, Turn("user", user + " [Answer calmly.]")])
        self.assertEqual(r.tokens, encode(prompt))
        self.assertEqual(r.base + r.tail(spoken, encode), encode(r.next_primer(spoken)))
        self.assertTrue(
            r.next_primer(spoken).endswith(user + END + MODEL + TEXT + spoken + END + USER + TEXT)
        )
        self.assertEqual(replay(r, encode, spoken), "primed")


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.req = request()
        self.tape = TokenTape(self.req)
        self.slot = self.tape.slot
        self.cache = Branch(self.slot, encode)
        self.ticket = self.cache.before_reply(self.req)
        self.assertEqual(self.ticket.status, "captured")
        self.spoken = "Understood."
        self.receipt = Receipt(self.req, self.spoken, self.req.next_primer(self.spoken), True, True)
        self.full = self.req.tokens + encode(self.spoken)
        self.tape.tokens = self.tape.ledger = self.full

    def finish(self, receipt=None):
        return self.cache.after_release(self.ticket, lambda: receipt or self.receipt)

    def test_active_runtime_identity_and_adversarial_edits(self):
        counts = isolation(self.req, encode, self.spoken)
        self.assertEqual(sum(counts.values()), 16)
        self.assertEqual(counts["primed"], 0)

    def test_ordinary_raw_no_save(self):
        self.assertEqual(replay(request(arm="raw"), encode, self.spoken), "ordinary_append")

    def test_guarded_cues_removed_after_reply(self):
        r = request(arm="guarded")
        self.assertNotIn("evidence=", r.next_primer(self.spoken))
        self.assertEqual(replay(r, encode, self.spoken), "primed")

    def test_scope_mismatch_does_not_disturb_another_turn(self):
        newer = request(owner=replace(self.req.owner, turn=3))
        self.tape.owner = newer.owner
        self.tape.tokens = self.tape.ledger = newer.base
        other = self.cache.before_reply(newer)
        self.assertEqual(self.finish(), "inactive")
        self.cache.cancel(self.ticket)
        self.tape.tokens = self.tape.ledger = newer.tokens + encode(self.spoken)
        receipt = replace(self.receipt, request=newer)
        self.assertEqual(self.cache.after_release(other, lambda: receipt), "primed")

    def test_ticket_is_an_unforgeable_object(self):
        copy = Ticket(self.ticket.status, self.ticket.size)
        self.assertEqual(self.cache.after_release(copy, lambda: self.receipt), "inactive")
        self.assertEqual(self.finish(), "primed")
        self.assertEqual(self.finish(), "inactive")

    def test_never_releases_speech_or_resets_before_barrier(self):
        self.assertEqual(self.cache.after_release(self.ticket, lambda: None), "unauthorized")
        self.assertEqual(self.finish(), "inactive")
        self.assertEqual(self.tape.tokens, self.full)
        self.assertFalse(self.tape.work)

    def test_check_lease_under_lock_and_accept_exact_suffix_only(self):
        def approved():
            self.assertTrue(self.slot.lock.locked())
            return self.receipt

        self.assertEqual(self.cache.after_release(self.ticket, approved), "primed")
        expected = encode(self.receipt.next_primer)
        self.assertEqual(self.slot.cursor(), Cursor(self.req.owner, expected))
        self.assertEqual(self.tape.tokens, expected)
        self.assertEqual(self.tape.work, [len(expected) - len(self.req.base)])

    def test_state_corruption_and_erasure(self):
        data = self.cache._held.data
        data[0] ^= 1
        self.assertEqual(self.finish(), "corrupt")
        self.assertFalse(any(data))
        self.assertEqual(self.tape.tokens, self.full)

    def test_cancel_erases_bytes(self):
        data = self.cache._held.data
        self.cache.cancel(self.ticket)
        self.assertFalse(any(data))
        self.assertEqual(self.finish(), "inactive")

    def test_current_tokens_changed_in_place(self):
        self.tape.tokens = self.tape.ledger = self.full[:4] + (93,) + self.full[5:]
        self.assertEqual(self.finish(), "different_reply")
        self.assertFalse(self.tape.work)

    def test_reject_changed_history_or_unsafe_spoken_content(self):
        receipt = replace(self.receipt, spoken="yes" + END)
        self.assertEqual(self.finish(receipt), "invalid_text")
        self.assertEqual(self.tape.tokens, self.full)

    def test_reject_tokenizer_drift_before_mutating_the_sequence(self):
        self.cache.encode = lambda text: encode(text)[:-1]
        self.assertEqual(self.finish(), "invalid_text")
        self.assertEqual(self.tape.tokens, self.full)

    def test_a_new_owner_cannot_inherit_a_save_in_progress(self):
        tape = TokenTape(self.req)
        save = tape.slot.save

        def transfer(data):
            n = save(data)
            tape.owner = replace(tape.owner, instance="new")
            return n

        tape.slot.save = transfer
        self.assertEqual(Branch(tape.slot, encode).before_reply(self.req).status, "failed_capture")

    def test_fail_closed_after_invalid_load(self):
        self.tape.llama_state_seq_set_data = lambda *args: 0
        self.assertEqual(self.finish(), "failed_restore")
        self.assertEqual(self.tape.ledger, ())
        self.assertEqual(self.tape.tokens, ())

    def test_failed_append_clears_the_sequence_and_raises(self):
        self.slot._prefill = lambda suffix: self.tape.prefill(suffix[:-1])
        with self.assertRaisesRegex(RuntimeError, "Incomplete history"):
            self.finish()
        self.assertEqual(self.slot.cursor().tokens, ())
        self.assertEqual(self.finish(), "inactive")

    def test_discard_context_if_clear_fails(self):
        self.tape.llama_memory_seq_rm = lambda *args: False
        with self.assertRaisesRegex(RuntimeError, "discard this context"):
            self.finish()
        self.assertEqual(self.finish(), "inactive")

    def test_invalid_ledger_is_not_reused(self):
        self.tape.tokens = self.tape.tokens[:-1]
        with self.assertRaisesRegex(RuntimeError, "ledger disagree"):
            self.finish()
        self.assertFalse(self.tape.work)

    def test_budget_caps(self):
        tape = TokenTape(self.req)
        self.assertEqual(Branch(tape.slot, encode, 1).before_reply(self.req).status, "state_limit")
        for cap in (True, 0, -1, 65 << 20):
            with self.assertRaises(ValueError):
                Branch(tape.slot, encode, cap)
        r = request(owner=replace(self.req.owner, context=len(self.req.tokens)))
        self.assertEqual(Branch(TokenTape(r).slot, encode).before_reply(r).status, "context_limit")
        self.assertEqual(self.cache.before_reply(self.req).status, "different_prefix")

    def test_late_overflow(self):
        spoken = "long" * 600
        receipt = replace(self.receipt, spoken=spoken, next_primer=self.req.next_primer(spoken))
        self.assertEqual(self.finish(receipt), "context_limit")
        self.assertEqual(self.tape.tokens, self.full)

    def test_short_write_never_arms_a_snapshot(self):
        tape = TokenTape(self.req)
        tape.llama_state_seq_get_data = lambda *args: 0
        self.assertEqual(Branch(tape.slot, encode).before_reply(self.req).status, "failed_capture")

    def test_binding_does_not_open_a_library_or_share_contexts(self):
        symbols = bind(Mock())
        self.assertEqual(len(symbols.llama_state_seq_get_data.argtypes), 4)
        symbols.llama_n_seq_max.return_value = 2
        with self.assertRaisesRegex(ValueError, "exclusive"):
            LlamaSlot(symbols, 1, lock=self.slot.lock, cursor=Mock(), record=Mock(), prefill=Mock())


if __name__ == "__main__":
    unittest.main()

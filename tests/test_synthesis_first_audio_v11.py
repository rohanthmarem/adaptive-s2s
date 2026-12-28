import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path

from inkling_duplex.confirmed_clause import ConfirmedReplies, PrivateHead, _EXCLUDED
from scripts.synthesis_first_audio_v11.archive import screen
from scripts.synthesis_first_audio_v11.counts import Observation, summarize
from scripts.synthesis_first_audio_v11.offline import text_modules

SPEC = json.loads((
    Path(__file__).resolve().parents[1] / "experiments/synthesis/first_audio_v11/spec.json"
).read_bytes())
STOPS = (248046, 248044)
HEAD = "The north entrance stays open,"
TAIL = "please use that door."
ANSWER = HEAD + " " + TAIL
SPECIAL = 248076


class Vocabulary:
    all_special_ids = (*STOPS, SPECIAL)

    def __init__(self, pieces, revisions=None):
        self.pieces = dict(enumerate(pieces))
        self.pieces[SPECIAL] = "again"
        self.revisions = revisions or {}
        self.during_decode = None

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Changed the native decoding options")
        if self.during_decode:
            action, self.during_decode = self.during_decode, None
            action()
        return self.revisions.get(len(ids), "".join(self.pieces[t] for t in ids))


class ConfirmedTests(unittest.TestCase):
    def setUp(self):
        self.runtime = self.enterContext(text_modules())
        self.owner = ConfirmedReplies()

    def begin(self, vocab):
        return self.owner.begin(vocab, STOPS, endpoint_confirmed=True, final_asr=True)

    def run_tokens(self, vocab, ids):
        turn = self.begin(vocab)
        heads = []
        stream = iter(ids)

        def step(last):
            token = next(stream)
            head = turn.observe(token)
            if head:
                heads.append(head)
            self.assertIsNone(self.owner.take(turn))
            return token

        actual, _, _ = self.runtime.greedy(step, STOPS, 40)
        result = self.runtime.decode(vocab, actual, STOPS)
        reason = turn.finish(actual)
        plan = self.owner.take(turn)
        self.assertIsNone(self.owner.take(turn))
        self.assertEqual(result["speakable"], plan is not None)
        if plan:
            self.assertEqual(" ".join(plan.parts), result["text"])
            self.assertEqual(plan.text, result["text"])
            self.assertTrue(all(part and part == part.strip() for part in plan.parts))
            self.assertEqual(reason, plan.reason)
        return heads, reason, plan

    def fragments(self, *pieces, stop=STOPS[0], revisions=None):
        return self.run_tokens(Vocabulary(pieces, revisions), [*range(len(pieces)), stop])

    def test_confirmed_boundary_only(self):
        for endpoint, final in [(False, False), (True, False), (False, True), (1, True)]:
            with self.assertRaises(ValueError):
                self.owner.begin(Vocabulary([]), STOPS, endpoint_confirmed=endpoint, final_asr=final)
        self.assertEqual(set(SPEC["rule"]["exclude"]), _EXCLUDED)

    def test_native_stop_after_successor_only_and_exact_original(self):
        for stop in STOPS:
            heads, reason, plan = self.fragments("  " + HEAD, " ", "p", TAIL[1:] + "  ", stop=stop)
            self.assertEqual(heads, [PrivateHead(HEAD, 3)])
            self.assertEqual(reason, "eligible")
            self.assertEqual(plan.parts, (HEAD, TAIL))
        head = "Well, it’s time to re-check the schedule;"
        heads, reason, plan = self.fragments(head, " choose the earlier train, then call me.")
        self.assertEqual(heads, [PrivateHead(head, 2)])
        self.assertEqual(plan.parts[0], head)
        self.assertEqual(reason, "eligible")

    def test_no_word_slicing_filler_or_unstable_cuts(self):
        for text in (
            "Sure, " + TAIL, "I really get what you mean, " + TAIL,
            "Open open open open open, " + TAIL,
            "The north entrance opens, " + TAIL,
            "Take the green train across town after lunch today, " + TAIL,
            "I said it, " + TAIL, "I know exactly what you mean, " + TAIL,
            "The train leaves at 1,000, " + TAIL,
            'You can use "north entrance," ' + TAIL,
            "Our meeting with Dr. Jones, " + TAIL,
            "The **north** entrance stays open, " + TAIL,
            "The north entrance stays open. " + TAIL,
            "The north entrance stays open— " + TAIL,
            HEAD, HEAD + "  " + TAIL, HEAD + "\n" + TAIL, HEAD + " …",
            HEAD + " go now.", HEAD + " and so on.", HEAD + " " + TAIL + " Next.",
            HEAD + " please pay $50.", HEAD + " please don’t forget…",
        ):
            with self.subTest(text=text):
                _, reason, plan = self.fragments(text)
                self.assertNotEqual(reason, "eligible")
                self.assertEqual(plan.parts, (text,))
        for head in (HEAD, "Take the green train across town after lunch;"):
            _, reason, plan = self.fragments(head, " check departure times.")
            self.assertEqual(reason, "eligible")
            self.assertEqual(plan.parts, (head, "check departure times."))

    def test_marker_split_across_ids_and_late_special_silence(self):
        for marker in ("<|", "|>", "<think>", "</think>", "__PHASE6_AUDIO_SLOT__"):
            for cut in range(1, len(marker)):
                heads, reason, plan = self.fragments(HEAD + " p", TAIL[1:], marker[:cut], marker[cut:])
                self.assertEqual(len(heads), 1)
                self.assertEqual(reason, "blocked")
                self.assertIsNone(plan)
        vocab = Vocabulary([HEAD + " p", TAIL[1:]])
        heads, reason, plan = self.run_tokens(vocab, [0, SPECIAL, 1, STOPS[0]])
        self.assertEqual(len(heads), 1)
        self.assertEqual(reason, "blocked")
        self.assertIsNone(plan)
        for blank in ("", "   ", "125.50", "..."):
            _, reason, plan = self.fragments(blank)
            self.assertEqual(reason, "blocked")
            self.assertIsNone(plan)

    def test_one_private_proposal_never_reused_after_revision(self):
        for temporary in (HEAD.upper() + " please", HEAD + " \ufffd", "<|bad", "changed"):
            heads, reason, plan = self.fragments(HEAD + " p", "lease", " use that door.", revisions={2: temporary})
            self.assertEqual(len(heads), 1)
            self.assertEqual(reason, "unstable")
            self.assertEqual(plan.parts, (ANSWER,))
        heads, reason, plan = self.fragments("changed", ANSWER, revisions={1: HEAD + " p"})
        self.assertEqual(len(heads), 1)
        self.assertNotEqual(reason, "eligible")
        self.assertEqual(plan.parts, ("changed" + ANSWER,))

    def test_limit_failure_and_inconsistent_terminal_sequence(self):
        heads, reason, plan = self.run_tokens(Vocabulary([HEAD + " p", " go"]), [0] + [1] * 39)
        self.assertEqual((len(heads), reason, plan), (1, "limited", None))
        turn = self.begin(Vocabulary([ANSWER]))
        turn.observe(0)
        with self.assertRaises(ValueError):
            turn.finish([0, STOPS[0]])
        with self.assertRaises(ValueError):
            turn.finish([0])
        self.assertIsNone(self.owner.take(turn))
        turn = self.begin(Vocabulary([ANSWER]))
        turn.observe(STOPS[0])
        with self.assertRaises(ValueError):
            turn.observe(0)
        with self.assertRaises(ValueError):
            turn.finish([STOPS[0]])
        self.assertIsNone(self.owner.take(turn))

    def test_failed_step_cannot_publish(self):
        turn = self.begin(Vocabulary([ANSWER]))

        def fail_after_proposal(last):
            if last is not None:
                raise FloatingPointError("Non-finite generation logits")
            self.assertIsNotNone(turn.observe(0))
            return 0

        with self.assertRaises(FloatingPointError):
            self.runtime.greedy(fail_after_proposal, STOPS, 40)
        self.assertIsNone(self.owner.take(turn))
        self.owner.cancel(turn)
        self.assertIsNone(self.owner.take(turn))

    def test_revoke_on_each_side_of_final_decode_and_before_take(self):
        for race in ("before", "proposal", "during_finish", "queued"):
            with self.subTest(race=race):
                vocab = Vocabulary([ANSWER])
                turn = self.begin(vocab)

                def cancel():
                    self.owner.cancel(turn)

                if race == "before":
                    cancel()
                if race == "proposal":
                    vocab.during_decode = cancel
                head = turn.observe(0)
                self.assertEqual(head is None, race in ("before", "proposal"))
                turn.observe(STOPS[0])
                if race == "during_finish":
                    vocab.during_decode = cancel
                reason = turn.finish([0, STOPS[0]])
                if race == "queued":
                    self.assertEqual(reason, "eligible")
                    cancel()
                else:
                    self.assertEqual(reason, "cancelled")
                self.assertIsNone(self.owner.take(turn))

    def test_successor_keeps_only_exact_complete_history(self):
        old = self.begin(Vocabulary([ANSWER]))
        old.observe(0)
        old.observe(STOPS[0])
        turn = self.begin(Vocabulary([ANSWER]))
        self.assertEqual(old.finish([0, STOPS[0]]), "cancelled")
        turn.observe(0)
        turn.observe(STOPS[1])
        turn.finish([0, STOPS[1]])
        self.owner.cancel(old)
        self.assertIsNone(self.owner.take(old))
        packet = self.owner.take(turn)
        self.assertIsNone(self.owner.take(turn))
        history = self.runtime.history()
        exchange = self.runtime.exchange("Which entrance?", packet.text, 0)
        history.offer(exchange)
        self.assertEqual(history.confirm(" ".join(packet.parts)), (exchange,))
        history.offer(exchange)
        self.assertEqual(history.confirm(packet.parts[0]), ())
        for invalid in (None, packet.text + " ", packet.text[:-1]):
            history.offer(exchange)
            self.assertEqual(history.confirm(invalid), ())
        with self.assertRaises(ValueError):
            self.runtime.exchange("Which entrance?", packet.text + "<think>", 0)


def generated(text, token=1):
    return {
        "status": "generated",
        "tokens": [token, 2, STOPS[0]],
        "prefixes": [text[:-1], text],
        "result": {
            "text": text, "generated_count": 3, "limited": False,
            "speakable": token != SPECIAL,
        },
    }


def fixture():
    identity = deepcopy(SPEC["input"])
    rows = []
    digest = hashlib.sha256()
    for i in range(460):
        sha = f"{i:064x}"
        digest.update(bytes.fromhex(sha))
        item = {
            "utterance_id": f"u{i // 2:03d}",
            "family_id": f"f{i // 20:02d}",
            "code": i % 5,
            "audio_sha256": sha,
        }
        cases = [
            generated(ANSWER),
            generated("Please use the north entrance."),
            generated(ANSWER, SPECIAL),
            {"status": "failure"},
            {"status": "cancelled"},
        ]
        rows.append(item | cases[i % len(cases)])
    identity["order_sha256"] = digest.hexdigest()
    return {
        "split": "validation", "decoder": deepcopy(identity["decoder"]),
        "special_ids": [*STOPS, SPECIAL], "rows": rows,
    }, identity


class ScreenTests(unittest.TestCase):
    def test_full_denomination_and_aggregates_only(self):
        archive, identity = fixture()
        report = screen(archive, identity)
        self.assertEqual(report["turns"], 460)
        self.assertEqual(report["hits"], 92)
        self.assertEqual(report["structural_upper_count"], 92)
        self.assertEqual(report["content_tokens_remaining_histogram"], {1: 92})
        self.assertEqual(report["repeated_valid_turns_after_first"], 182)
        self.assertEqual(report["reasons"], {
            "eligible": 92, "no_boundary": 92, "blocked": 92, "failure": 92, "cancelled": 92,
        })
        self.assertEqual(report["cluster"]["families"], 23)
        self.assertEqual(report["cluster"]["interval"], [0.2, 0.2])
        self.assertNotIn(HEAD, json.dumps(report))
        self.assertFalse(report["timed_claim"])
        self.assertFalse(report["promotion"])
        with self.assertRaises(ValueError):
            screen(archive, SPEC["input"])

    def test_every_turn_matters_and_nonpositive_miss_bound(self):
        def scenario(count):
            return summarize([
                Observation(str(i // 20), "eligible", True, True, 8, "repeat")
                if i < count else Observation(str(i // 20), "limited", proposed=True)
                for i in range(460)
            ])

        self.assertEqual(scenario(230)["decision"], "impossible")
        borderline = scenario(231)
        self.assertEqual(borderline["decision"], "inconclusive")
        self.assertEqual(borderline["discarded"], {"limited": 229})
        self.assertLess(borderline["cluster"]["interval"][0], 0.4)
        self.assertEqual(borderline, scenario(231))
        self.assertEqual(scenario(460)["decision"], "eligible_for_review")
        with self.assertRaises(ValueError):
            summarize([Observation("one", "cancelled")] * 460)

    def test_fail_closed_for_wrong_panel_or_source(self):
        for change in (
            lambda a: a.update(split="unregistered"),
            lambda a: a["decoder"].update(mode="off"),
            lambda a: a["decoder"].update(arm="different"),
            lambda a: a["rows"].pop(),
            lambda a: a["rows"].reverse(),
            lambda a: a["rows"][1].update(a["rows"][0]),
            lambda a: a["rows"][0].update(family_id="other"),
            lambda a: a["rows"][0].update(code=True),
            lambda a: a["rows"][0].update(teacher_response="forbidden"),
            lambda a: a.update(special_ids=[248046]),
            lambda a: a["rows"][0].update(tokens=[STOPS[0], 2, STOPS[1]]),
            lambda a: a["rows"][0].update(tokens=[1, 2]),
            lambda a: a["rows"][0].update(prefixes=[ANSWER]),
            lambda a: a["rows"][0]["result"].update(speakable=False),
            lambda a: a["rows"][0]["result"].update(text="wrong"),
            lambda a: a["rows"][2]["result"].update(speakable=True),
            lambda a: a["rows"][3].update(tokens=[1]),
        ):
            archive, identity = fixture()
            change(archive)
            with self.assertRaises(ValueError):
                screen(archive, identity)

    def test_live_stopping_rule_and_late_blocked_head(self):
        archive, identity = fixture()
        archive["rows"][0].update(
            tokens=[1] * 40, prefixes=[ANSWER] * 40,
            result=dict(text=ANSWER, generated_count=40, limited=True, speakable=False),
        )
        text = ANSWER + "<think>"
        archive["rows"][2].update(
            tokens=[1, 2, STOPS[1]], prefixes=[ANSWER, text],
            result=dict(text=text, generated_count=3, limited=False, speakable=False),
        )
        report = screen(archive, identity)
        self.assertEqual(report["proposals"], 93)
        self.assertEqual(report["discarded"], {"blocked": 1, "limited": 1})
        self.assertEqual(report["hits"], 91)

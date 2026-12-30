from collections import deque
from unittest import TestCase

from scripts.decode_d58.policy import Branch, Guide, Revoked


class Boundary:
    live = True
    offered = False
    repeated = False
    special = frozenset({19})

    def current(self):
        return self.live

    def open_for(self, token):
        return not (self.offered or self.repeated or token in self.special or token >= 248044)


class Target:
    vocab = 248320
    _text = object()

    def __init__(self, boundary, outputs):
        self.outputs = outputs
        self.boundary = boundary
        self.transitions = []
        self.commits = []
        self.closed = False
        self.cancel = None
        self.fail = None

    def result(self, history, stage):
        if self.cancel == stage:
            self.boundary.live = False
        if self.fail == stage:
            raise FloatingPointError(stage)
        self.transitions.append(tuple(history))
        token = self.outputs.get(tuple(history), (history[-1] + 1) % 1000)
        return Branch(token, tuple(history), [list(history), len(history), tuple(history[-3:])])

    def prefill(self, tokens, cache):
        return self.result(list(tokens), "prefill")

    def single(self, token, cache):
        return self.result(cache[0] + [token], "single")

    def pair(self, token, draft, cache):
        first = self.result(cache[0] + [token], "first")
        second = self.result(first.state[0] + [draft], "second")
        return first, second

    def committed(self, branch, cache):
        self.commits.append((tuple(cache[0]), cache[1], cache[2]))
        if self.cancel == "commit":
            self.boundary.live = False

    def close(self):
        self.closed = True


class Draft:
    def __init__(self, boundary, ids):
        self.boundary = boundary
        self.ids = deque(ids)
        self.received = []
        self.closed = False
        self.cancel = False

    def next_id(self, shifts):
        self.received.append(tuple(shifts))
        if self.cancel:
            self.boundary.live = False
        value = self.ids.popleft()
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self):
        self.closed = True


class Counterfactual(TestCase):
    def start(self, guesses=(), cap=192, outputs=None):
        self.boundary = Boundary()
        self.target = Target(self.boundary, outputs or {})
        self.draft = Draft(self.boundary, guesses)
        self.cache = [None, None, None]
        self.guide = Guide(self.target, self.draft, self.boundary, (248046, 248044), cap)
        self.ids = []
        self.prompt = (10, 11, 12)

    def pull(self):
        token = self.guide._decision(list(self.prompt if not self.ids else self.ids[-1:]), self.cache, None)
        prior = self.prompt + tuple(self.ids)
        self.assertEqual(self.cache, [list(prior), len(prior), prior[-3:]])
        self.assertEqual(self.target.commits[-1], (prior, len(prior), prior[-3:]))
        self.ids.append(token)
        return token

    def disposed(self):
        self.guide.close()
        self.guide.close()
        self.assertFalse(self.cache)
        self.assertTrue(self.target.closed)
        self.assertTrue(self.draft.closed)
        self.assertIsNone(self.guide.pending)
        self.assertFalse(self.guide.shifts)

    def test_bonus_is_private_until_next_authorized_pull(self):
        self.start([14, 16])
        self.assertEqual(self.pull(), 13)
        self.assertFalse(self.draft.received)
        self.assertEqual(self.pull(), 14)
        self.assertIsNotNone(self.guide.pending)
        self.assertEqual(self.guide.hits, 0)
        self.assertEqual(len(self.target.commits), 2)
        self.assertEqual(self.cache[0], [10, 11, 12, 13])
        self.assertEqual(self.pull(), 15)
        self.assertEqual(self.guide.hits, 1)
        self.assertEqual(len(self.target.transitions), 3)
        self.assertEqual(self.pull(), 16)
        self.assertEqual(self.draft.received, [
            ((self.prompt, (11, 12, 13)),),
            ((self.prompt + (13,), (14,)), (self.prompt + (13, 14), (15,))),
        ])
        self.disposed()

    def test_misses_pay_both_rows_and_never_advance_either_cache_into_a_guess(self):
        self.start([91, 14, 16, 92])
        for _ in range(5):
            self.pull()
        self.assertEqual(self.ids, [13, 14, 15, 16, 17])
        self.assertEqual(self.guide.kinds, ["prefill", "pair", "pair", "pair", "bonus"])
        self.assertEqual((self.guide.attempts, self.guide.hits), (3, 1))
        self.assertIn(self.prompt + (13, 91), self.target.transitions)
        self.assertEqual(self.draft.received[1], ((self.prompt + (13,), (14,)),))
        self.assertFalse(any(91 in step[0] for step in self.target.commits))
        self.disposed()

    def test_alternating_miss_hit_rolls_back_only_the_uncommitted_branch(self):
        self.start([903, 15, 904, 18, 905])
        self.boundary.special = frozenset()
        for _ in range(8):
            self.pull()
        self.assertEqual(self.ids, list(range(13, 21)))
        self.assertEqual((self.guide.attempts, self.guide.hits), (5, 2))
        self.assertEqual([len(x) for x in self.draft.received], [1, 1, 2, 1, 2])
        self.disposed()

    def test_offer_or_repeat_on_first_verified_row_discards_matching_bonus(self):
        for flag in ("offered", "repeated"):
            with self.subTest(flag=flag):
                self.start([14])
                self.pull()
                self.pull()
                setattr(self.boundary, flag, True)
                self.assertEqual(self.pull(), 15)
                self.assertEqual(self.pull(), 16)
                self.assertEqual(self.guide.kinds, ["prefill", "pair", "single", "single"])
                self.assertEqual(self.guide.hits, 0)
                self.assertEqual(len(self.target.transitions), 5)
                self.assertFalse(self.guide.shifts)
                self.disposed()

    def test_non_observable_or_special_row_forbids_bonus_and_future_drafts(self):
        for value in (19, 248103):
            with self.subTest(value=value):
                self.start([value], outputs={(10, 11, 12, 13): value})
                self.pull()
                self.assertEqual(self.pull(), value)
                self.pull()
                self.pull()
                self.assertEqual(self.guide.kinds, ["prefill", "pair", "single", "single"])
                self.assertEqual(self.guide.hits, 0)
                self.disposed()

    def test_stop_in_prefill_first_or_bonus_is_final(self):
        for stop in (248044, 248046):
            for step in (1, 2, 3):
                with self.subTest(step=step, stop=stop):
                    key = (10, 11, 12, 13, 14)[:2 + step]
                    self.start([stop if step == 2 else 14], outputs={key: stop})
                    for _ in range(step):
                        self.pull()
                    self.assertEqual(self.ids[-1], stop)
                    self.assertIsNone(self.guide.pending)
                    self.assertFalse(self.guide.shifts)
                    self.assertEqual(self.guide.hits, int(step == 3))
                    with self.assertRaises(ValueError):
                        self.pull()
                    self.disposed()

    def test_cap_never_consumes_an_extra_token(self):
        for cap, kinds in ((1, ["prefill"]), (2, ["prefill", "single"]),
                           (3, ["prefill", "pair", "bonus"]), (4, ["prefill", "pair", "bonus", "single"])):
            with self.subTest(cap=cap):
                self.start([14], cap)
                for _ in range(cap):
                    self.pull()
                self.assertEqual(self.guide.kinds, kinds)
                self.assertEqual(len(self.target.transitions), cap)
                self.assertFalse(self.guide.shifts)
                with self.assertRaises(ValueError):
                    self.pull()
                self.disposed()

    def test_debt_at_tenth_miss_and_budget_at_twentieth_check(self):
        for guesses, hits, count in (([0] * 10, 0, 10), ([14] + [0] * 13, 1, 14),
                                     (list(range(14, 54, 2)), 20, 20)):
            with self.subTest(hits=hits):
                self.start(guesses)
                self.boundary.special = frozenset()
                for _ in range(45):
                    self.pull()
                self.assertEqual(self.ids, list(range(13, 58)))
                self.assertEqual((self.guide.attempts, self.guide.hits), (count, hits))
                self.assertFalse(self.draft.ids)
                self.assertEqual(self.guide.kinds[-1], "single")
                self.disposed()

    def test_observer_closure_at_prefill_never_reads_mtp(self):
        self.start()
        self.pull()
        self.boundary.offered = True
        self.pull()
        self.assertEqual(self.guide.kinds, ["prefill", "single"])
        self.disposed()

    def test_revoke_at_every_compute_or_commit_boundary(self):
        for where in ("before", "prefill", "draft", "first", "second", "commit", "pending", "single"):
            with self.subTest(where=where):
                self.start([14])
                if where not in ("before", "prefill"):
                    self.pull()
                if where == "pending":
                    self.pull()
                if where in ("before", "pending"):
                    self.boundary.live = False
                if where == "single":
                    self.boundary.offered = True
                self.target.cancel = where
                self.draft.cancel = where == "draft"
                before = len(self.ids)
                with self.assertRaises(Revoked):
                    self.pull()
                self.assertTrue(self.guide.closed)
                self.assertEqual(len(self.ids), before)
                self.assertFalse(self.cache)
                self.disposed()

    def test_nonfinite_rejected_row_also_aborts(self):
        for where in ("prefill", "draft", "first", "second", "single"):
            with self.subTest(where=where):
                self.start([FloatingPointError() if where == "draft" else 990])
                self.target.fail = where
                if where != "prefill":
                    self.pull()
                self.boundary.offered = where == "single"
                with self.assertRaises(FloatingPointError):
                    self.pull()
                self.assertTrue(self.guide.closed)
                self.assertFalse(self.cache)
                self.disposed()

    def test_no_injected_approval_history_or_cache_switch(self):
        for malformed in (None, (), iter(()), {"unowned": 1}):
            self.start()
            with self.assertRaises(ValueError):
                self.guide._decision(list(self.prompt), malformed, None)
            self.assertTrue(self.target.closed and self.draft.closed)
            self.assertFalse(self.target.transitions)
            if type(malformed) is dict:
                self.assertEqual(malformed, {"unowned": 1})
        for field in ("history", "cache", "tone", "arity"):
            with self.subTest(field=field):
                self.start([14])
                self.pull()
                self.pull()
                cache = list(self.cache) if field == "cache" else self.cache
                ids = {"history": [42], "arity": [14, 15]}.get(field, [14])
                with self.assertRaises(ValueError):
                    self.guide._decision(ids, cache, 2 if field == "tone" else None)
                self.assertFalse(self.cache)
                self.assertTrue(self.guide.closed)
                self.disposed()

    def test_invalid_choice_is_not_an_ordinary_miss(self):
        for guess in (True, 248320, -1, 14.0):
            with self.subTest(guess=guess):
                self.start([guess])
                self.pull()
                with self.assertRaises(ValueError):
                    self.pull()
                self.assertEqual(len(self.target.transitions), 1)
                self.disposed()

    def test_wrong_target_width_or_corrupt_state_closes_before_publish(self):
        for share_live in (False, True):
            self.start([14])
            self.pull()
            shared = [1, 2, 3]
            self.target.pair = lambda *args: (Branch(14, 1, shared), Branch(15, 2, self.cache if share_live else shared))
            with self.assertRaises(ValueError):
                self.pull()
            self.assertEqual(len(self.target.commits), 1)
            self.disposed()
        for token, state in ((248320, [1, 2, 3]), (14, [1]), (True, [1, 2, 3])):
            with self.subTest(token=token, state=state):
                self.start([14])
                self.pull()
                self.target.pair = lambda *args: (Branch(14, 1, [1, 2, 3]), Branch(token, 2, state))
                with self.assertRaises(ValueError):
                    self.pull()
                self.assertFalse(self.cache)
                self.assertTrue(self.guide.closed)
                self.disposed()

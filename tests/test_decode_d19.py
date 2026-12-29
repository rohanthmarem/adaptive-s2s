from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import decode_d19 as trial
from scripts import decode_d19_audit as audit
from scripts import decode_d19_memory as memory


class Array:
    def __init__(self, shape, dtype="half", label=None):
        self.shape = shape
        self.dtype = dtype
        self.label = label

    def __getitem__(self, key):
        dims = tuple(len(range(n)[k]) for n, k in zip(self.shape, key))
        return Array((*dims, *self.shape[len(key):]), self.dtype, self.label)


class Operations:
    float16 = "half"
    float32 = "float"

    @staticmethod
    def arange(n):
        return range(n)

    @staticmethod
    def take(source, indices, axis):
        shape = list(source.shape)
        shape[axis] = len(indices)
        return Array(tuple(shape), source.dtype, source.label)


def empty():
    return [SimpleNamespace(keys=None, values=None, offset=0, step=256) if i % 4 == 3
            else Linear() for i in range(24)]


class Linear(list):
    def __init__(self):
        super().__init__([None, None])
        self.lengths = None
        self.left_padding = None


def populated():
    cache = empty()
    for i, slot in enumerate(cache):
        if i % 4 == 3:
            slot.keys = Array((1, 2, 256, 256), label=(i, "k"))
            slot.values = Array((1, 2, 256, 256), label=(i, "v"))
            slot.offset = 64
        else:
            slot[0] = Array((1, 3, 6144), label=(i, "tail"))
            slot[1] = Array((1, 16, 128, 128), "float", (i, "state"))
    return cache


def sample(n, arm):
    retained = 18 * (3 if arm == "compact" else n + 3) * 6144 * 2
    return dict(tokens=n, arm=arm, retained=retained, released=0, peak=retained + n * 6144 * 2,
                exact=True, wall_ns=7000, cpu_ns=6500)


class StaticPrefixTests(unittest.TestCase):
    def setUp(self):
        self.prefix = tuple(range(64))
        self.prompt = list(range(75)) + [248070] + [248076] * 8 + [248071] + list(range(28))

    def test_system_boundary(self):
        render = lambda **kwargs: self.prompt[:70] + [99] + self.prompt[70:]
        self.assertEqual(trial.system_prefix(render, "static", 99), self.prefix)
        for end in (63, 1001):
            with self.assertRaises(ValueError):
                trial.system_prefix(render, "static", end)

    def test_no_audio_in_snapshot(self):
        altered = self.prompt.copy()
        altered[22] = 248076
        with self.assertRaises(ValueError):
            trial.system_prefix(lambda **kwargs: altered + [99], "static", 99)

    def test_shared_prefix_allows_later_history_and_text_only_changes(self):
        self.assertTrue(trial.eligible(self.prefix, self.prompt, 64))
        self.prompt[64] = 386
        self.prompt[-2] = 801
        self.assertTrue(trial.eligible(self.prefix, self.prompt, 64))
        self.prompt[63] = 386
        self.assertFalse(trial.eligible(self.prefix, self.prompt, 64))

    def test_enforce_geometry_limit_and_current_span(self):
        for n, expected in ((103, False), (104, True), (160, True), (161, False)):
            sequence = (self.prompt + [22] * 60)[:n]
            self.assertEqual(trial.eligible(self.prefix, sequence, 96), expected)
        for limit in (0, 98, True):
            self.assertFalse(trial.eligible(self.prefix, self.prompt, limit))
        for pos, value in ((74, 248070), (81, 7), (84, 8), (-1, 248071), (-1, 248076)):
            sequence = self.prompt.copy()
            sequence[pos] = value
            self.assertFalse(trial.eligible(self.prefix, sequence, 64))

    def test_snapshot_is_compact_and_fresh_requests_have_distinct_containers(self):
        source = populated()
        state = trial.capture(Operations, source)
        self.assertEqual(len(state), 24)
        a, b = empty(), empty()
        trial.resume(state, a)
        trial.resume(state, b)
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            self.assertIsNot(left, right)
            if i % 4 == 3:
                self.assertEqual((left.offset, left.step), (64, 192))
                self.assertEqual(left.keys.shape, (1, 2, 64, 256))
                self.assertEqual(left.values.label, (i, "v"))
                self.assertIsNot(left.keys, source[i].keys)
                left.keys = None
                self.assertEqual(right.keys.label, (i, "k"))
            else:
                self.assertIsNot(left[0], source[i][0])
                self.assertEqual(left[0].label, (i, "tail"))
                left[0], left[1] = None, None
                self.assertEqual(right[1].label, (i, "state"))

    def test_malformed_state_never_resumes(self):
        for mutate in (lambda c: c.pop(), lambda c: setattr(c[3], "offset", 63),
                       lambda c: setattr(c[0], "lengths", [1]),
                       lambda c: setattr(c[2][0], "shape", (1, 2, 6144)),
                       lambda c: setattr(c[2][1], "dtype", "int8"),
                       lambda c: setattr(c[7].keys, "shape", (1, 4, 256, 128))):
            cache = populated()
            mutate(cache)
            with self.assertRaises(ValueError):
                trial.capture(Operations, cache)

    def test_reject_existing_request_or_partial_state(self):
        state = trial.capture(Operations, populated())
        with self.assertRaises(ValueError):
            trial.resume(state, populated())
        with self.assertRaises(ValueError):
            trial.resume(state[:-1], empty())
        with self.assertRaises(ValueError):
            trial.resume(state[::-1], empty())
        cache = empty()
        cache[19].step = 128
        with self.assertRaises(ValueError):
            trial.resume(state, cache)
        self.assertTrue(all(c[0] is None for i, c in enumerate(cache) if i % 4 != 3))

    def test_compaction_preserves_every_state_except_tail_storage(self):
        cache = populated()
        prior = [(c.keys, c.values) if i % 4 == 3 else tuple(c) for i, c in enumerate(cache)]
        tails = trial.compact(Operations, cache)
        self.assertEqual(len(tails), 18)
        for i, slot in enumerate(cache):
            if i % 4 == 3:
                self.assertEqual((slot.keys, slot.values), prior[i])
            else:
                self.assertIs(slot[1], prior[i][1])
                self.assertIsNot(slot[0], prior[i][0])
                self.assertEqual(slot[0].label, prior[i][0].label)


class Prompt:
    ndim = 2

    def __init__(self, ids):
        self.ids = ids
        self.shape = (1, len(ids))

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self

    def tolist(self):
        return self.ids.copy()


class Engine(Operations):
    int32 = "int"

    @staticmethod
    def array(data, dtype):
        size = len(data[0])
        return Array((1, size), dtype, tuple(data[0]) if size > 1 else data[0][0])

    @staticmethod
    def argmax(logits, axis):
        return SimpleNamespace(item=lambda: logits.label)

    @staticmethod
    def isfinite(logits):
        return logits.label is not None

    @staticmethod
    def all(ok):
        return SimpleNamespace(item=lambda: ok)

    @staticmethod
    def eval(*args):
        if len(args) not in (2, 20, 48):
            raise AssertionError("Unexpected number of materialized controls")


class Model:
    width = 1024
    text = SimpleNamespace(make_cache=empty)

    def __init__(self):
        self.prefills = []
        self.calls = []
        self.index = 0

    def prefix(self, prompt, pad, *, code):
        return Array(prompt.shape, "int"), Array((*prompt.shape, 1024), label=code)

    def backbone(self, ids, *, cache):
        self.prefills.append((ids.shape, ids.label))
        cache[:] = populated()

    def advance(self, ids, cache, embeddings=None):
        if embeddings is not None:
            self.calls.append((ids.shape[1], cache[3].offset, embeddings.label))
            if cache[3].offset == 64 and cache[0][0].label != (0, "tail"):
                raise AssertionError("Contaminated system state")
            cache[:] = populated()
            cache[0][0].label = "user"
            self.index = embeddings.label
        else:
            if ids.shape != (1, 1) or ids.label != self.index:
                raise AssertionError("Changed feedback token")
            self.index = 91
        return Array((1, 101), label=self.index)

    def generate(self, prompt, pad, stops, limit, **features):
        return [42], 0.0, 0.0


def greedy(step, stops, limit):
    tokens = []
    for _ in range(limit):
        tokens.append(step(tokens[-1] if tokens else None))
        if tokens[-1] in stops:
            break
    return tokens, 0.0, 0.0


class BehaviorTests(unittest.TestCase):
    def setUp(self):
        self.request = Prompt(list(range(75)) + [248070] + [248076] * 8 + [248071] + list(range(28)))
        self.model = Model()
        self.rows = [sample(n, arm) for n, arm in memory.schedule()]

    def decoder(self, arm="reuse", observe=None, witness=None):
        return trial.NativeTrial(self.model, tuple(range(64)), arm, self.rows, mx=Engine,
                                 greedy=greedy, observe=observe, witness=witness)

    def test_reuse_leaves_each_conditioning_and_stop_live(self):
        events = []
        proof = audit.Checkpoint(lambda a: (a.shape, a.label, a.dtype))
        decoder = self.decoder(observe=lambda prior, *_: events.append(prior), witness=proof)
        for code in (55, 77, 91):
            tokens, first, total = decoder.generate(self.request, 1, [91], 8, code=code)
            self.assertEqual(tokens, [91] if code == 91 else [code, 91])
            self.assertLessEqual(first, total)
        self.assertEqual(events, [None, 55, None, 77, None])
        self.assertEqual(self.model.prefills, [((1, 64), tuple(range(64)))])
        self.assertEqual(proof.checks, 6)
        self.assertEqual(self.model.calls, [(49, 64, code) for code in (55, 77, 91)])
        self.assertEqual((decoder.builds, decoder.hits, decoder.bypasses), (1, 2, 0))

    def test_split_and_compact_controls_never_hit(self):
        for arm, builds, rows, prior in (("split", 2, 49, 64), ("compact", 0, 113, 0)):
            decoder = self.decoder(arm)
            for _ in range(2):
                self.assertEqual(decoder.generate(self.request, 1, [91], 1, code=22)[0], [22])
                self.assertEqual(self.model.calls[-1], (rows, prior, 22))
            self.assertEqual((decoder.builds, decoder.hits), (builds, 0))

    def test_miss_discards_state_and_preserves_baseline(self):
        decoder = self.decoder()
        decoder.generate(self.request, 1, [91], 3, code=22)
        different = self.request.ids.copy()
        different[1] = 70
        self.assertEqual(decoder.generate(Prompt(different), 1, [91], 1, code=11)[0], [42])
        decoder.generate(self.request, 1, [91], 3, code=75)
        self.assertEqual((decoder.builds, decoder.hits, decoder.bypasses), (2, 0, 1))

    def test_mutated_shared_state_disqualifies_hit(self):
        witness = audit.Checkpoint(lambda a: (a.shape, a.label, a.dtype))

        def alter(saved):
            witness(saved)
            if witness.checks == 1:
                saved[12][1].label = "overwritten"

        decoder = self.decoder(witness=alter)
        with self.assertRaisesRegex(ValueError, "prefix changed"):
            decoder.generate(self.request, 1, [91], 1, code=18)
        self.assertEqual(decoder.generate(self.request, 1, [91], 1, code=19)[0], [19])
        self.assertEqual((decoder.builds, decoder.hits), (2, 0))

    def test_nonfinite_result_is_never_published_or_retained(self):
        decoder = self.decoder()
        with self.assertRaises(FloatingPointError):
            decoder.generate(self.request, 1, [91], 3, code=None)
        self.assertEqual(decoder.generate(self.request, 1, [91], 3, code=23)[0], [23, 91])
        self.assertEqual((decoder.builds, decoder.hits), (2, 0))

    def test_revoked_call_does_not_leak_next_token_or_state(self):
        events = []

        def revoke(prior, *unused):
            events.append(prior)
            if len(events) == 1:
                raise InterruptedError

        decoder = self.decoder(observe=revoke)
        with self.assertRaises(InterruptedError):
            decoder.generate(self.request, 1, [91], 3, code=44)
        self.assertEqual(decoder.generate(self.request, 1, [91], 3, code=65)[0], [65, 91])
        self.assertEqual(events, [None, None, 65])
        self.assertEqual((decoder.builds, decoder.hits), (2, 0))

    def test_closing_releases_state_and_disallows_reentry(self):
        def reenter(*unused):
            with self.assertRaises(RuntimeError):
                decoder.generate(self.request, 1, [91], 1, code=55)
            with self.assertRaises(RuntimeError):
                decoder.close()

        decoder = self.decoder(observe=reenter)
        decoder.generate(self.request, 1, [91], 2, code=61)
        decoder.close()
        with self.assertRaises(RuntimeError):
            decoder.generate(self.request, 1, [91], 2, code=61)

    def test_runtime_or_bridge_switch_cannot_hit_saved_state(self):
        with patch.object(memory, "release", return_value={"version": 2}):
            with self.assertRaisesRegex(ValueError, "another runtime"):
                trial.native_trial(self.model, None, None, None, "reuse", self.rows, {"version": 1})
        decoder = trial.NativeTrial(self.model, tuple(range(64)), "reuse", self.rows, mx=Engine,
                                    greedy=greedy, bridge=object())
        self.assertEqual(decoder.generate(self.request, 1, [91], 1, bridge=object())[0], [42])
        self.assertEqual((decoder.bypasses, decoder.builds), (1, 0))

    def test_incomplete_allocator_evidence_blocks_all_candidates(self):
        self.rows.pop()
        for arm in ("reuse", "split", "compact"):
            with self.assertRaises(ValueError):
                self.decoder(arm)
        self.assertEqual(self.model.prefills, [])


class AuditTests(unittest.TestCase):
    @staticmethod
    def trace(changed=None, last=11):
        trace = audit.Trace(113, lambda a: (a.shape, a.label, a.dtype))
        for index, prior in enumerate((None, last)):
            cache = populated()
            for layer in cache[3::4]:
                layer.offset = 113 + index
            logits = Array((1, 248320), label=index)
            if changed is not None and index == 1:
                changed(logits, cache)
            trace(prior, logits, cache)
        return trace

    def test_reference_observes_original_advance_in_order(self):
        class Stock(Model):
            def generate(self, prompt, pad, stops, limit, **features):
                cache = self.text.make_cache()
                ids, x = self.prefix(prompt, pad, **features)
                first = self.advance(ids, cache, x)
                token = SimpleNamespace(shape=(1, 1), label=first.label, item=lambda: first.label)
                last = self.advance(token, cache)
                return [first.label, last.label]

        observed = []
        model = Stock()
        reference = audit.Reference(model, lambda last, scores, _: observed.append((last, scores.label)))
        request = Prompt([77] * 108)
        self.assertEqual(reference.generate(request, 1, [91], 9, code=68), [68, 91])
        self.assertEqual(observed, [(None, 68), (68, 91)])
        self.assertEqual(model.generate(request, 1, [91], 9, code=45), [45, 91])
        self.assertEqual(len(observed), 2)

    def test_text_bypass_audits_unembedded_prefill_as_first_step(self):
        class TextModel(Model):
            def generate(self, prompt, pad, stops, limit, **features):
                cache = self.text.make_cache()
                self.advance(Array(prompt.shape, "int"), cache)
                return [42], 0.0, 0.0

            def advance(self, ids, cache, embeddings=None):
                return Array((1, 248320), label=42)

        rows = [sample(n, arm) for n, arm in memory.schedule()]
        received = []
        decoder = trial.NativeTrial(TextModel(), tuple(range(64)), "reuse", rows, mx=Engine,
                                    greedy=greedy, observe=lambda last, *_: received.append(last))
        for _ in range(2):
            self.assertEqual(decoder.generate(Prompt([77] * 110), 1, [91], 1)[0], [42])
        self.assertEqual(received, [None, None])
        self.assertEqual((decoder.bypasses, decoder.builds, decoder.hits), (2, 0, 0))

    def test_covers_all_active_state_and_raw_scores(self):
        trace = self.trace()
        scores, states = trace.frames[0]
        self.assertEqual(scores[0], (1, 248320))
        self.assertEqual(states[6][0], (1, 2, 113, 256))
        self.assertEqual(trace.frames[1][1][7][0], (1, 2, 114, 256))
        self.assertEqual(audit.compare(trace, self.trace(), [11, 91], [11, 91], [91], 9),
                         {"steps": 2, "logit_checks": 2, "cache_checks": 96})

    def test_identity_of_winner_cannot_hide_one_changed_member(self):
        for choice in (lambda s, c: s, lambda s, c: c[14][0], lambda s, c: c[18][1],
                       lambda s, c: c[23].keys, lambda s, c: c[3].values):
            other = self.trace(lambda s, c: setattr(choice(s, c), "label", 872))
            with self.assertRaises(ValueError):
                audit.compare(self.trace(), other, [11, 91], [11, 91], [91], 9)

    def test_invalid_offsets_or_allocations_fail_closed(self):
        with self.assertRaises(ValueError):
            self.trace(lambda s, c: setattr(c[15], "offset", 115))
        with self.assertRaises(ValueError):
            self.trace(lambda s, c: setattr(c[11].values, "shape", (1, 2, 320, 256)))
        with self.assertRaises(ValueError):
            self.trace(lambda s, c: setattr(c[6], "left_padding", [0]))

    def test_feedback_stop_and_cap_remain_exact(self):
        with self.assertRaises(ValueError):
            self.trace(last=8).verify([11, 91], [91], 9)
        with self.assertRaises(ValueError):
            self.trace().verify([11, 91], [11, 91], 9)
        with self.assertRaises(ValueError):
            self.trace().verify([11, 55], [91], 9)
        self.assertEqual(len(self.trace().verify([11, 55], [91], 2)), 2)
        with self.assertRaises(ValueError):
            audit.compare(self.trace(), self.trace(), [11, 91], [11, 77], [91, 77], 9)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(n, arm) for n, arm in memory.schedule()]

    def test_wrong_runtime_never_allocates(self):
        mx = SimpleNamespace(default_device=lambda: "gpu", gpu="gpu", metal=SimpleNamespace(is_available=lambda: True))
        with patch.object(memory, "release", return_value={"test": 1}), patch.object(memory, "allocation") as run:
            with self.assertRaises(ValueError):
                memory.measure(mx, {"test": 2}, self.fail)
            mx.gpu = "other"
            with self.assertRaises(ValueError):
                memory.measure(mx, {"test": 1}, self.fail)
            run.assert_not_called()

    def test_first_unfunded_block_stops_remaining_allocations(self):
        entries = []
        for row in self.rows:
            row["retained"] = 18 * 3 * 6144 * 2
        mx = SimpleNamespace(default_device=lambda: "gpu", gpu="gpu", metal=SimpleNamespace(is_available=lambda: True))
        with patch.object(memory, "release", return_value={}), patch.object(memory, "allocation", side_effect=self.rows):
            with self.assertRaises(ValueError):
                memory.measure(mx, {}, entries.append)
        self.assertEqual(entries, self.rows[:4])

    def test_smallest_of_two_pairs_must_cover_extra_reserve(self):
        first = self.rows[1]["retained"] + memory.BUDGET + memory.RESERVE
        self.rows[3]["retained"] = first
        self.assertEqual(memory.qualify(self.rows), memory.BUDGET + memory.RESERVE)
        self.rows[3]["retained"] -= 1
        with self.assertRaises(ValueError):
            memory.qualify(self.rows)

    def test_fixed_size_arithmetic(self):
        self.assertEqual(memory.BUDGET, 18 * (1048576 + 36864) + 6 * 131072)
        self.assertEqual(memory.qualify(self.rows), 18 * 104 * 6144 * 2)

    def test_no_retention_means_no_qualification(self):
        for row in self.rows:
            row["retained"] = 18 * 3 * 6144 * 2
        with self.assertRaises(ValueError):
            memory.qualify(self.rows)

    def test_refuse_partial_reordered_and_noisy_controls(self):
        for rows in (self.rows[:-1], self.rows[::-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                memory.qualify(rows)
        for key, value in (("arm", "other"), ("tokens", 101), ("exact", False), ("released", 1),
                           ("wall_ns", 0), ("cpu_ns", 0), ("retained", -1), ("peak", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                memory.qualify([self.rows[0] | {key: value}, *self.rows[1:]])

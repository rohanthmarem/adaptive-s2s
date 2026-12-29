import hashlib
import json
import runpy
import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

import inkling_duplex
import scripts
from scripts import v6_reply_draft_inputs as draft
from scripts import v6_reply_projection as screen

PLAN = "08" * 32
EOS, PAD = 248046, 248044
PROMPT = [0, 67540, 248070, *[248076] * 8, 248071, 42]
ANSWER = [19, 33, EOS]
VALUES = bytes(range(256)) * 64
ORDER = [f"{i:064x}" for i in range(16)]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def ids(values):
    return b"".join(i.to_bytes(8, "little", signed=True) for i in values)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sample(index, audio, answer=ANSWER):
    gate = draft.Witness(PROMPT.copy(), audio)
    gate.observe_prefix(ids(PROMPT), 3, VALUES, VALUES)
    result = {"generated_count": len(answer), "limited": answer[-1] not in (EOS, PAD)}
    gate.observe_output(ids(answer), result)
    return gate.finish({"status": "generated", "tokens": list(answer), "result": result})


def documents():
    rows, evidence = draft.collect(ORDER, sample)
    selection = {"plan_sha256": PLAN, "roster_sha256": draft.roster(ORDER), "recordings": 16}
    source = selection | {"rows": evidence}
    trace = screen.HEADER | {"source_sha256": digest(encode(source)), "rows": rows}
    return selection, source, trace


class Selection(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(utterance_id=f"{i // 2:03d}", audio_sha256=f"{i:064x}", split="validation")
                     for i in range(460)]
        self.full = digest(b"".join(i.to_bytes(32, "big") for i in range(460)))

    def test_physical_order_includes_equal_pairs(self):
        self.assertEqual(draft.select(self.rows, self.full), ORDER)

    def test_verify_whole_roster_before_selection(self):
        for rows in (self.rows[:-1], self.rows[::-1], self.rows[:-1] + [self.rows[-2]]):
            with self.assertRaises(ValueError):
                draft.select(rows, self.full)
        with self.assertRaises(ValueError):
            draft.select(self.rows, "01" * 32)

    def test_reject_unselected_wrong_split(self):
        self.rows[-1]["split"] = "train"
        with self.assertRaises(ValueError):
            draft.select(self.rows, self.full)

    def test_right_pad_only_and_exact_width(self):
        full = PROMPT + [47] * (99 - len(PROMPT))
        self.assertEqual(draft.unpad(full), full)
        padded = PROMPT + [PAD] * (99 - len(PROMPT))
        self.assertEqual(draft.unpad(padded), PROMPT)
        for invalid in (padded[1:], padded + [PAD], padded[:-1] + [14], [PAD] * 99):
            with self.assertRaises(ValueError):
                draft.unpad(invalid)

    def test_unambiguous_slot_band(self):
        for change in ([248076], [248071], [248070], [PAD]):
            with self.assertRaises(ValueError):
                draft.first_slot(PROMPT + change)
        ids = PROMPT.copy()
        ids[5], ids[-1] = ids[-1], ids[5]
        with self.assertRaises(ValueError):
            draft.first_slot(ids)


class Boundaries(unittest.TestCase):
    def test_full_signed_int64_bytes_include_high_bits_and_terminal(self):
        row, observed = sample(0, ORDER[0])
        self.assertEqual(observed["prompt_sha256"], digest(ids(PROMPT)))
        self.assertEqual(observed["answer_sha256"], digest(ids(ANSWER)))
        self.assertEqual(row["slots_sha256"], digest(VALUES))
        self.assertEqual((observed["slot_start"], observed["prompt_length"]), (3, len(PROMPT)))

    def test_stop_at_first_or_last_position_and_cap(self):
        for answer in ([EOS], [PAD], [11] * 39 + [PAD], [11] * 40):
            row, observed = sample(0, ORDER[0], answer)
            self.assertEqual(row["limited"], answer == [11] * 40)
            self.assertEqual(observed["generated_count"], len(answer))

    def test_early_stop_missing_stop_overrun_and_invalid_id(self):
        for answer in ([11], [EOS, 11, EOS], [22] * 40 + [PAD], [248320, EOS], [True, EOS], [-1, EOS]):
            with self.assertRaises(ValueError):
                sample(0, ORDER[0], answer)

    def test_reject_offset_slot_and_prompt_drift_before_forward(self):
        raw = ids(PROMPT)
        for args in ((raw, 4, VALUES, VALUES), (raw, 3, VALUES[::-1], VALUES),
                     (raw, 3, VALUES[:-1], VALUES[:-1]), (raw[::-1], 3, VALUES, VALUES)):
            with self.assertRaises(ValueError):
                draft.Witness(PROMPT, ORDER[0]).observe_prefix(*args)

    def test_reject_missing_or_repeated_boundaries(self):
        gate = draft.Witness(PROMPT, ORDER[0])
        with self.assertRaises(ValueError):
            gate.observe_output(ids(ANSWER), {})
        gate.observe_prefix(ids(PROMPT), 3, VALUES, VALUES)
        with self.assertRaises(ValueError):
            gate.observe_prefix(ids(PROMPT), 3, VALUES, VALUES)
        with self.assertRaises(ValueError):
            gate.finish({"status": "generated"})
        gate.observe_output(ids(ANSWER), {"limited": False, "generated_count": 3})
        with self.assertRaises(ValueError):
            gate.observe_output(ids(ANSWER), {})

    def test_reject_same_length_replaced_return(self):
        gate = draft.Witness(PROMPT, ORDER[0])
        gate.observe_prefix(ids(PROMPT), 3, VALUES, VALUES)
        result = {"limited": False, "generated_count": 3}
        gate.observe_output(ids([19, 34, EOS]), result)
        with self.assertRaises(ValueError):
            gate.finish({"status": "generated", "tokens": ANSWER, "result": result})

    def test_one_call_per_recording_no_deduplication(self):
        calls = []

        def generate(index, audio):
            calls.append(audio)
            return sample(index, audio)

        rows, evidence = draft.collect(ORDER, generate)
        self.assertEqual(calls, ORDER)
        self.assertEqual(len(rows), len(evidence))
        self.assertEqual(len({r["slots_sha256"] for r in rows}), 1)

    def test_first_drift_stops_without_reading_later_rows(self):
        calls = []

        def generate(index, audio):
            calls.append(index)
            return sample(index, audio, [49, EOS] if index == 3 else ANSWER)

        with self.assertRaisesRegex(ValueError, "repeated_greedy"):
            draft.collect(ORDER, generate)
        self.assertEqual(calls, [0, 1, 2, 3])


class Archive(unittest.TestCase):
    def test_screen_accepts_exact_seal_without_raw_ids_in_result(self):
        selection, source, trace = documents()
        raw, roster = encode(trace), selection["roster_sha256"]
        draft.audit(raw, encode(source), PLAN, roster)
        output = screen.evaluate(raw, digest(raw), roster)
        self.assertEqual(output["recordings"], 16)
        self.assertEqual(output["total"]["post_first"], 32)
        self.assertNotIn("prompt_ids", json.dumps(output))

    def test_each_proof_field_independently_required(self):
        selection, source, trace = documents()
        for key, value in source["rows"][0].items():
            changed = ("aa" * 32 if isinstance(value, str) else 0)
            with self.subTest(key=key), self.assertRaises(ValueError):
                draft.verify(trace["rows"][0], source["rows"][0] | {key: changed}, ORDER[0])
        with self.assertRaises(ValueError):
            draft.audit(encode(trace), encode(source), "bb" * 32, selection["roster_sha256"])

    def test_reject_drift_after_sealing(self):
        selection, source, trace = documents()
        for key, value in (("tokens", [22, 33, EOS]), ("prompt_ids", [*PROMPT, 17]),
                           ("limited", 0), ("text", "excluded"), ("slots_sha256", "99" * 32)):
            with patch.dict(trace["rows"][-1], {key: value}), self.assertRaises(ValueError):
                draft.audit(encode(trace), encode(source), PLAN, selection["roster_sha256"])

    def test_reject_truncated_or_reordered_panel(self):
        selection, source, trace = documents()
        for rows in (trace["rows"][:-1], trace["rows"][::-1], trace["rows"] * 2):
            with self.assertRaises(ValueError):
                draft.audit(encode(trace | {"rows": rows}), encode(source), PLAN, selection["roster_sha256"])

    def test_reject_foreign_generation_and_duplicate_key(self):
        selection, source, trace = documents()
        for change in ({"method": "cpu"}, {"max_new_tokens": 40.0}, {"stops": [PAD]}, {"split": "test"}):
            with self.assertRaises(ValueError):
                draft.audit(encode(trace | change), encode(source), PLAN, selection["roster_sha256"])
        with self.assertRaises(ValueError):
            draft.read(b'{"rows":[],"rows":[]}')

    def test_private_readback_requires_all_file_pins_and_complete_ledger(self):
        selection, source, trace = documents()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            lines = [encode({"index": i, "stage": stage}) for i in range(16)
                     for stage in ("reserved", "generated")]
            (folder / "requests.jsonl").write_bytes(b"".join(lines))
            pins = {"roster_sha256": selection["roster_sha256"], "requests_sha256": digest(b"".join(lines))}
            for name, obj in (("selection", selection), ("source", source), ("trace", trace)):
                (folder / f"{name}.json").write_bytes(encode(obj))
                pins[name + "_sha256"] = digest(encode(obj))
            self.assertEqual(draft.verify_trace(folder, pins, PLAN), encode(trace))
            for key in pins:
                with self.assertRaises(ValueError):
                    draft.verify_trace(folder, pins | {key: "ee" * 32}, PLAN)
            partial = b"".join(lines[:-1])
            (folder / "requests.jsonl").write_bytes(partial)
            with self.assertRaisesRegex(ValueError, "request_ledger"):
                draft.verify_trace(folder, pins | {"requests_sha256": digest(partial)}, PLAN)

    def test_stage_needs_prior_success_under_same_plan(self):
        now = datetime(2026, 12, 29, tzinfo=UTC)
        with TemporaryDirectory() as tmp, patch.object(draft, "OUTPUT", Path(tmp).resolve()):
            folder = draft.OUTPUT / "synthetic"
            folder.mkdir()
            report = dict(plan_sha256=PLAN, stage="synthetic", passed=True, released=now.isoformat())
            for change in ({}, {"passed": False}, {"plan_sha256": "00" * 32}, {"stage": "screen"}):
                raw = encode(report | change)
                (folder / "result.json").write_bytes(raw)
                if change:
                    with self.assertRaises(ValueError):
                        draft.prior("capture", digest(raw), PLAN, now)
                else:
                    self.assertEqual(draft.prior("capture", digest(raw), PLAN, now), report)


class Tensor:
    def __init__(self, values, dtype="i64"):
        self.values = values
        self.dtype = dtype
        if type(values[0]) in (list, tuple):
            self.shape = len(values), len(values[0])

    def __getitem__(self, indices):
        return Tensor([self.values[i] for i in indices], self.dtype)

    def tolist(self):
        return list(map(list, self.values))

    def numpy(self):
        values = self.values[0] if hasattr(self, "shape") else self.values
        return SimpleNamespace(tobytes=lambda: ids(values))


def simulated_turn(*, slot=3, replace_answer=False, replace_prompt=False):
    def eye(n, dtype):
        return Tensor([[float(i == j) for i in range(n)] for j in range(n)], dtype)

    def decode(vocab, tokens, stops):
        return dict(generated_count=len(tokens), limited=False, speakable=True,
                    text=vocab.decode(tokens[:-1]))

    def greedy(step, stops, limit):
        result = []
        for _ in range(limit):
            result.append(step(result[-1] if result else None))
            if result[-1] in stops:
                break
        return result, 0.1, 0.2

    values = SimpleNamespace(shape=(1, 8, 1024), dtype=SimpleNamespace(str="<f2"), tobytes=lambda: VALUES)
    apple = SimpleNamespace(audio_span=lambda *args: (slot, values), greedy_ids=greedy)

    def generate(prompt, pad, stops, limit, *, bridge, slots):
        apple.audio_span(prompt, 1024, bridge, slots, False)
        answer = iter(ANSWER)
        result = apple.greedy_ids(lambda _: next(answer), stops, limit)
        if replace_answer:
            result[0][0] += 1
        return result

    packed = SimpleNamespace(ids=tuple(PROMPT + ([4] if replace_prompt else [])), codes=(2,), exchanges=0)
    standins = {
        "torch": SimpleNamespace(tensor=Tensor, eye=eye, int64="i64", float32="f32"),
        "inkling_duplex.delivery_tokens": SimpleNamespace(DELIVERIES=range(5), SLOTS=8),
        "inkling_duplex.spoken_history": SimpleNamespace(
            projected_spans=lambda *args: [(3, values)], pack_dialogue=lambda *args: packed,
            InvalidDialogue=ValueError,
        ),
    }
    config = dict(mode="audio", table_sha256=PLAN, max_new_tokens=40)
    source = dict(decoder=config, stops=[EOS, PAD])
    data = SimpleNamespace(PLAN={"system": "stub", "decoding": config},
                           TRAINING={"max_prompt": 99}, FROZEN={"pad": PAD})
    call = SimpleNamespace(Resources=SimpleNamespace, data=data, voice=SimpleNamespace(VoiceReplies=object),
                           reply=SimpleNamespace(decode=decode, InvalidTurn=RuntimeError))
    model = SimpleNamespace(vocab=248320, generate=generate)
    vocab = SimpleNamespace(decode=lambda tokens, **kwargs: "x" * len(tokens))
    with (
        patch.dict(sys.modules, standins),
        patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]),
        patch.object(inkling_duplex, "apple_generation", apple, create=True),
        patch.multiple(scripts, v6_delivery_call=call, v6_delivery_pool=None, v6_delivery_pool_call=None,
                       create=True),
    ):
        dialogue = SimpleNamespace(**runpy.run_path(str(ROOT / "scripts/v6_dialogue_call.py")))
        with patch.object(scripts, "v6_dialogue_call", dialogue, create=True):
            return draft.capture_one(model, object(), vocab, source, ORDER[0], "fixture", PROMPT.copy(), 2)


class DialogueWiring(unittest.TestCase):
    def test_unmodified_respond_and_v11_greedy_tap(self):
        self.assertEqual(simulated_turn(), sample(0, ORDER[0]))

    def test_refuse_shifted_slot(self):
        with self.assertRaisesRegex(ValueError, "slot_layout"):
            simulated_turn(slot=4)

    def test_refuse_native_return_drift(self):
        with self.assertRaisesRegex(ValueError, "Greedy token trace mismatch"):
            simulated_turn(replace_answer=True)

    def test_refuse_changed_packed_prompt(self):
        with self.assertRaisesRegex(ValueError, "Production request drift"):
            simulated_turn(replace_prompt=True)


if __name__ == "__main__":
    unittest.main()

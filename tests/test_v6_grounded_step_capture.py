import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_capture as capture
from scripts import v6_grounded_step_references as references


def synthetic_decoder():
    vocabulary = step.surface.SPECIAL + ("=Here",)
    weights = np.zeros((4, len(vocabulary)))
    weights[0, 1] = 1.0
    weights[1, 2] = 1.0
    return step.surface.State(frozenset(), {"a": 0}, np.zeros(2), vocabulary, {"ready": 0, "inside": 1}, weights)


def fake_infer(name, layout, value):
    if layout.signature() != value:
        raise AssertionError("Wrong feature binding")
    present = step.Decision((0, 1, 2), 1, 2.0, 1.0, (0.5, -0.5))
    absent = step.Decision((), -1, -2.0, -1.0, (0.0, 0.0))
    return (present if layout.request and name != "no_added" else absent), present


def dummy_packet():
    item = step.Input("Mend boot 801, skip boot 809. Now ask me.", "Can you help?")
    return capture.Packet((item,))


def synthetic_capture():
    packet = dummy_packet()
    decoder = synthetic_decoder()
    seen = []

    def encode(layout):
        seen.append(layout)
        return layout.signature()

    with patch.object(step, "candidates", return_value=np.array([[0.0, 0.0], [2.0, -2.0]])):
        table, clocks = capture.learned(
            "held", packet, {k: k for k in step.HEADS}, encode, fake_infer, None, None, decoder, lambda: None,
        )
    return packet, decoder, table, clocks, seen


class CaptureTest(unittest.TestCase):
    def test_three_contexts_separate_signs_null_and_swap(self):
        packet, decoder, table, clocks, seen = synthetic_capture()
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[0], seen[2])
        self.assertFalse(seen[1].request)
        self.assertFalse(any(word in ("801", "809") for layout in seen for word in layout.words))
        self.assertEqual(clocks["sum_to_first"]["n"], 2)
        self.assertEqual(clocks["shared_read"]["n"], 1)
        item = packet.items[0]
        outputs = capture.replay_row(decoder, item, 0, "held", table, False)
        for sign in step.SIGNS:
            main = outputs["shared"][sign]
            swapped = outputs["swapped_identifiers"][sign]
            self.assertEqual(main.text, "Mend boot 801")
            self.assertEqual(swapped.text, "Mend boot 809")
            self.assertEqual(main.sources, swapped.sources)
            self.assertEqual(outputs["no_request"][sign].selected, ())
            self.assertEqual(outputs["no_added"][sign].selected, ())
            self.assertEqual(outputs["forced_choice"][sign].selected, main.selected)
        np.testing.assert_array_equal(capture.binding(table, table["index"][:, 0]), [[2.0, -2.0]])
        np.testing.assert_array_equal(capture.binding(table, table["index"][:, 1]), [[0.0, 0.0]])

    def test_trace_covers_text_sources_operations_and_stops_but_not_clocks(self):
        reply = step.render(synthetic_decoder(), "Turn wheel 877.", (0, 1, 2), 1)
        original = capture.trace(reply)
        np.testing.assert_array_equal(original, capture.trace(replace(reply, timings_ns=(1, 4, 11))))
        for changes in (
            {"text": reply.text + " "}, {"stopped": not reply.stopped}, {"selected": (0,)},
            {"operations": (0,)}, {"sources": (2, 1, 0, -1)},
        ):
            self.assertFalse(np.array_equal(original, capture.trace(replace(reply, **changes))))

    def test_no_partial_capture_and_no_misaligned_join(self):
        packet, decoder, table, _, _ = synthetic_capture()
        for name, address, value in (
            ("refs", (0, 0), int(table["refs"][0, 0]) ^ 1), ("offsets", (1,), 1),
            ("path", (0, 0, 1), -1), ("index", (0, 1), -2), ("index", (0, 1), 2),
            ("candidates", (0, 1), 5), ("margins", (0, 0, 1), np.nan), ("trace", (0, 0, 0), 0),
            ("margins", (0, 1, 0), 1), ("margins", (0, 1, 2), 1),
            ("margins", (0, 4, 0), 0), ("index", (0, 4), 0),
        ):
            altered = {k: a.copy() for k, a in table.items()}
            altered[name][address] = value
            with self.assertRaises(ValueError, msg=name):
                capture.validate("held", packet, altered, False)
        table["trace"][0, 0, 0, 4] ^= 1
        with self.assertRaises(ValueError):
            capture.replay_row(decoder, packet.items[0], 0, "held", table, False)
        with self.assertRaises(ValueError):
            capture.check_alignment(table, table | {"candidates": -table["candidates"]})
        with self.assertRaises(ValueError):
            capture.unpack(capture.pack({"held": table}), {"held": packet}, False)

    def test_gate_can_only_veto_retained_path(self):
        packet = dummy_packet()
        table = capture.blanks("held", packet, True)
        table["trace"].fill(1)
        table["index"].fill(-1)
        table["candidates"].fill(0)
        table["path"][0, :2, :3] = (0, 1, 2)
        table["permitted"][0] = (True, False)
        capture.validate("held", packet, table, True)
        table["path"][0, 1, :3] = (4, 5, 6)
        with self.assertRaises(ValueError):
            capture.validate("held", packet, table, True)

    def test_query_omission_is_invariant_across_siblings(self):
        packet, _, table, _, _ = synthetic_capture()
        original, = packet.items
        pair = capture.Packet((original, replace(original, request="Anything new?")))
        twin = {k: np.concatenate([v, v]) for k, v in table.items()}
        twin["refs"] = pair.refs()
        twin["offsets"] = np.array([0, 2, 4], np.int64)
        capture.validate("held", pair, twin, False)
        twin["margins"][1, step.SYSTEMS.index("no_request"), 0] -= 1.0
        with self.assertRaises(ValueError):
            capture.validate("held", pair, twin, False)

    def test_independent_baselines_use_the_same_candidates_and_selectors(self):
        from scripts import v6_apply_policy_capture as frozen

        packet = dummy_packet()
        table = capture.blanks("held", packet, True)
        table["index"][0] = [1, 0, -1, 0, 0, 1]
        table["candidates"].fill(0)
        messages = tuple(x.messages() for x in packet.items)
        packet = capture.Packet(packet.items, messages)
        audit = {k: table[k] for k in ("offsets", "candidates")}
        audit["digests"] = frozen.frozen.digests(messages)
        choices = dict(zip(references.REFERENCE_RULES, table["index"].T.copy(), strict=True))
        old = {"P59": (audit, {}, {})}
        with patch.object(frozen, "selections", return_value=choices):
            references.parity("P59", packet, table, old)
            table["index"][0, 1] = -1
            with self.assertRaises(ValueError):
                references.parity("P59", packet, table, old)

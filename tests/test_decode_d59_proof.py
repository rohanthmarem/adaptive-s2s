from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from inkling_duplex.sentence_preview import _ids
from scripts.decode_d59 import guard, reference
from scripts.decode_d59.audit import operators
from scripts.decode_d59.contract import ORDER, TRIPLES
from scripts.reasoning_audio_repair.common import pin


def authority():
    base = dict(input_pcm_sha256="a" * 64, prompt_sha256=_ids([2] * 44), code=1, speech_sha256="b" * 64,
                token_sha256=_ids([*range(68), 248046]), generated_count=69, prompt_tokens=44,
                input_samples=79680, limited=False, incomplete=False, status="candidate",
                pcm_sha256="c" * 64, samples=436896, rate=24000)
    identities = dict(asr_sha256="d" * 64, text_sha256="e" * 64, sentence_sha256=[str(i) * 64 for i in range(4)],
                      eligible=True)
    signature = base | identities
    cue = {key: signature[key] for key in ("asr_sha256", "input_pcm_sha256", "input_samples", "code", "speech_sha256")}
    decoder = signature | dict(phrases=1, repeated_trigrams=0, first_token_s=0.01, first_phrase_s=0.4,
                               decoder_setup_s=0.005, decoder_active_s=0.28, decoder_elapsed_s=0.32)
    return SimpleNamespace(baseline=base, signature=pin(signature)), dict(
        cue=cue, decoder=decoder, delivery=dict(decision_ns=500_000_000)
    )


class ParityTests(unittest.TestCase):
    def test_text_equivalence_does_not_excuse_changed_prompt_ordinary_id_or_stop(self):
        for key, value in (("token_sha256", _ids([*range(68), 248044])),
                           ("token_sha256", _ids([0, 2, 1, *range(3, 68), 248046])),
                           ("prompt_sha256", _ids([2] * 43 + [3])), ("limited", True), ("eligible", False),
                           ("generated_count", 68), ("text_sha256", "0" * 64), ("repeated_trigrams", 1)):
            contract, trace = authority()
            trace["decoder"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                reference.language_signature(trace, contract)

    def test_capture_and_cue_identity_required(self):
        for key in ("code", "asr_sha256", "speech_sha256", "input_samples", "input_pcm_sha256"):
            contract, trace = authority()
            trace["cue"][key] = 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                reference.language_signature(trace, contract)

    def test_renderer_cannot_mutate_approved_language(self):
        contract, trace = authority()
        language = reference.language_signature(trace, contract)
        note = dict(route="clause", pieces_sha256=["5" * 64, "6" * 64, *language["sentence_sha256"][1:]])
        oracle = dict(parts=[dict(text=key) for key in note["pieces_sha256"]],
                      audio=dict(frames=441216, pcm_sha256="f" * 64))
        played = reference.render_signature(language, note, oracle)
        trace["signature_sha256"] = pin(played)
        view = reference.delivery_view(trace, played)
        self.assertEqual(len(trace["decoder"]["sentence_sha256"]), 4)
        self.assertEqual(len(view["decoder"]["sentence_sha256"]), 5)
        self.assertEqual(pin(language), contract.signature)
        self.assertEqual(played["token_sha256"], language["token_sha256"])
        with self.assertRaises(ValueError):
            reference.delivery_view(trace, played | dict(samples=played["samples"] - 1))
        oracle["parts"].reverse()
        with self.assertRaises(ValueError):
            reference.render_signature(language, note, oracle)

    def test_cannot_route_helper_after_preview_or_miss_preview_ops(self):
        self.assertEqual(operators("clause", 4, dict(scope=[0, 48, 48], ops=[]))["counts"]["helpers"], 0)
        for i, scope in ((0, [1, 48, 48]), (1, [1, 48, 48]), (4, [0, 47, 48]), (5, [0, 48, 48])):
            with self.subTest(i=i), self.assertRaises(ValueError):
                operators("clause", i, dict(scope=scope, ops=[]))

    def test_only_matched_warm_triples_enter_timing(self):
        self.assertEqual(tuple(sorted(i for group in TRIPLES for i in group)), tuple(range(1, 13)))
        for a, b, c in TRIPLES:
            self.assertEqual((ORDER[a], ORDER[b], ORDER[c]), ("control", "tiles", "clause"))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            self.assertEqual(sum(t[i] < t[j] for t in TRIPLES), 2)


class AdmissionTests(unittest.TestCase):
    def test_negative_screen_forbids_pace_and_can_be_exported(self):
        def stage(name, plan, previous):
            self.assertNotEqual(name, "pace")
            return dict(pace_allowed=False, decision="bound_veto"), {}

        root = MagicMock()
        root.__truediv__.return_value.exists.return_value = False
        with (patch.object(guard, "OUTPUT", root), patch.object(guard, "read_stage", side_effect=stage),
              patch.object(guard, "checkpoint", return_value="d" * 64)):
            with self.assertRaises(ValueError):
                guard.preceding("pace", "p")
            self.assertEqual(set(guard.preceding("export", "p")[1]), {"synthetic", "screen"})
            root.__truediv__.return_value.exists.return_value = True
            with self.assertRaises(ValueError):
                guard.preceding("export", "p")

    def test_pressure_swap_ram_backing_and_growth_are_independent(self):
        initial = dict(ram=9394, diskpages=6394, out=7)
        swap = [32, 810, 1]
        receipt = dict(initial=initial, swap_initial=swap)
        self.assertTrue(guard.admitted(receipt, True, 6144, initial, swap))
        for changed in (dict(ram=9393), dict(diskpages=6393), dict(out=8)):
            self.assertFalse(guard.admitted(receipt, True, 6144, initial | changed, swap))
        for current in ([32, 810, 2], [32, 809, 1], [32.01, 810, 1]):
            self.assertFalse(guard.admitted(receipt, False, 6144, initial, current))
        self.assertFalse(guard.admitted(receipt, False, 6144, initial | dict(ram=3749), swap))
        self.assertFalse(guard.admitted(receipt, False, 6144, initial | dict(diskpages=2579), swap))

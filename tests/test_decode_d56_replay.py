from __future__ import annotations

import unittest
from types import SimpleNamespace

from scripts.decode_d49_seal import CONTROL_SHA, operations
from scripts.decode_d56.audit import voice
from tests.test_decode_d56 import spans
from tests.test_decode_d56_route import pair


def evidence(variant="tiles"):
    candidate = variant == "tiles"
    marks, steps, issued = spans()
    frames = [229376, 65024, 81408, 48128]
    records = pair([128, 11, 5, 768]) * 48
    contract = SimpleNamespace(candidate="b" * 64, control={"offer_after": 34},
                               segments=[dict(frames=n) for n in frames],
                               dimensions=operations(records)["dimensions_sha256"])
    delivery = dict(status="accepted", terminal="stop", offer_after=34, decision_ns=7300, steps_ns=steps,
                    wall_ns=12500, work=[], audio=dict(leading_zeros=0, release_ns=[9000, 10000, 11000, 12000]))
    trace = dict(variant=variant, delivery=delivery, jobs=[], disposed=True, warm_ops=[], graph=marks,
                 warm_scope=[0, 48, 48] if candidate else None,
                 library_sha256=contract.candidate if candidate else CONTROL_SHA,
                 voice_warm_ns=810, voice_cpu_ns=790, disposal_begin_ns=16900, disposal_end_ns=17000,
                 cycle_start_ns=100, cycle_end_ns=17100, cycle_cpu_ns=14500, admitted_to_capture_ns=1200)
    for i, n in enumerate(frames):
        t = 8000 + 1000 * i if i else issued
        stop = 8900 + i * 1000
        span = stop - t - 10
        delivery["work"].append(dict(preview=i == 0, released=True, creates=1, generated_frames=n, discard_ns=None,
                                     issued_ns=t, start_ns=t + 10, end_ns=stop, wall_ns=span, thread_cpu_ns=span - 1,
                                     create_ns=span - 2, decoder_overlap_ns=100 if i == 0 else 0))
        trace["jobs"].append(dict(preview=i == 0, finished=True, aborted=False, calls=1, frames=n, wall_ns=span,
                                  thread_cpu_ns=span - 1, scope=[int(i == 0), 48, 48] if candidate else None,
                                  ops=records if candidate and not i else []))
    row = dict(ns=dict(request_cpu=12400, tts_cpu=sum(j["thread_cpu_ns"] for j in trace["jobs"]),
                       end_to_ready=10000, request_to_ready=9000, request_to_private_pcm=8900,
                       request_to_decision=7300, capture_to_ready=15000), counts={})
    return trace, row, contract


class ReconstructTest(unittest.TestCase):
    def test_exact_preview_clock_and_only_one_metered_job(self):
        for variant in ("tiles", "control"):
            trace, row, contract = evidence(variant)
            result = voice(trace, row, contract)
            self.assertEqual([job["ops"]["counts"]["helpers"] for job in result["jobs"]],
                             [96 if variant == "tiles" else 0, 0, 0, 0])
            self.assertEqual(row["ns"]["first_release_overhead"], 100)
            self.assertEqual(row["ns"]["first_wait_for_voice"], 1600)
            self.assertEqual(row["ns"]["ideal_end_to_ready"], 9736)
            self.assertEqual(row["counts"]["voice_jobs"], 4)
            self.assertEqual(row["ns"]["helper_cpu"], 432 if variant == "tiles" else 0)

    def test_changed_operator_dimensions_fail_even_when_slices_add_up(self):
        trace, row, expected = evidence()
        trace["jobs"][0]["ops"] = pair([256, 11, 5, 768]) * 48
        with self.assertRaises(ValueError):
            voice(trace, row, expected)

    def test_reject_spliced_graph_evidence(self):
        trace, row, expected = evidence()
        trace["graph"][1][2] = trace["graph"][0][2]
        with self.assertRaises(ValueError):
            voice(trace, row, expected)

    def test_disabled_library_route_cannot_be_forged_by_empty_tail(self):
        trace, row, expected = evidence()
        trace["jobs"][3]["scope"] = None
        with self.assertRaises(ValueError):
            voice(trace, row, expected)

    def test_no_acceptance_of_terminal_or_timing_drift(self):
        for mutate in (
            lambda t: t["delivery"].update(terminal="length"),
            lambda t: t["delivery"].update(offer_after=33),
            lambda t: t["delivery"]["audio"].update(leading_zeros=1),
            lambda t: t["delivery"]["audio"]["release_ns"].__setitem__(0, 7200),
            lambda t: t["delivery"]["work"][1].update(issued_ns=8999),
            lambda t: t["jobs"][2].update(aborted=True),
            lambda t: t.update(warm_scope=[1, 48, 48]),
            lambda t: t.update(library_sha256=CONTROL_SHA),
        ):
            trace, row, expected = evidence()
            mutate(trace)
            with self.subTest(change=mutate), self.assertRaises(ValueError):
                voice(trace, row, expected)

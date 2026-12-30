import importlib.util
import json
from copy import deepcopy

import pytest

from scripts import v6_d53_receipt as receipt


SPEC = importlib.util.spec_from_file_location("d53_public_stubs", "tests/test_decode_d53.py")
STUBS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STUBS)


@pytest.fixture(scope="module")
def screen():
    return STUBS.screen(STUBS.panel())


def test_paired_cost_deadlines_and_clocks(screen):
    data = receipt.project(screen)
    assert data["study"] == "D53"
    assert data["qualified"] and data["substitution"] and not data["inconclusive"]
    assert not data["promotion"] and data["asr_only"] and data["exposed_inputs"] == 4
    assert data["origin"] == "scheduled_end_of_input"
    assert data["completion_origin"] == "scheduled_packet_arrival"
    early, base = (data["arms"][k] for k in ("early", "staged"))
    assert (early["misses"], base["misses"], early["deadlines"], data["packet_count_per_arm"]) == (0, 15, 392, 396)
    assert early["events"] == dict(private=15, committed=15, discarded=0, additional_encodes=0)
    assert early["native_ns"]["prepare"]["total"] == 7_500_000
    assert early["native_ns"]["ordinary"]["n"] == 17
    assert early["encoder_calls"] == base["encoder_calls"] == 32
    assert early["ready_by_consumption"] == early["ready_by_scheduled_demand_min"] == 15
    assert data["arms"]["wheel"]["encoder_calls"] is None
    assert early["workers_cpu_ns"] == 9_000_000_000 and early["turn_cpu_ns"] == 8_000_000_000
    assert [early["groups"][key]["n"] for key in ("eligible", "anterior", "other")] == [15, 15, 362]
    pair = data["comparisons"]["staged"]
    assert pair["misses_delta"] == -15 and pair["new_misses"] == 0 and pair["rescued_misses"] == 15
    assert pair["paired_cpu_p50_ns"] == -110_000_000
    assert pair["turn_cpu_delta_ns"] == pair["workers_cpu_delta_ns"] == -440_000_000
    assert pair["groups"]["eligible"]["rescued_misses"] == 15
    assert pair["identity"] and pair["failed"] == []


def test_export_has_no_raw_records(screen):
    local = deepcopy(screen)
    local["private"] = local["aggregate"]["early"]["ns"]["turn_cpu"]["secret"] = "do not publish"
    data = receipt.project(local)
    body = json.dumps(data)
    assert "do not publish" not in body and "out/decode/" not in body
    assert not any(k in body for k in ('"worker_sha256"', '"by_clip"', '"turns"', '"line_clock"', '"pcm"'))
    assert all(pin not in body for pin in screen["worker_sha256"])


def test_discarded_work_is_retained():
    workers = STUBS.panel()
    tape = STUBS.trial(workers)["preview"]
    tape[30] = 2
    tape[30:30] = [4, *tape[7:30]]
    data = receipt.project(STUBS.screen(workers))
    assert not data["qualified"] and not data["substitution"]
    early = data["arms"]["early"]
    assert early["events"] == dict(private=15, committed=14, discarded=1, additional_encodes=1)
    assert early["encoder_calls"] == 33
    assert early["discard_reasons"] == {"reason_unrecorded": 1}
    assert early["turn_cpu_ns"] == 8_000_000_000


def test_identity_failure_keeps_cost_and_redacts_private_keys():
    workers = STUBS.panel()
    trace = STUBS.trial(workers)
    trace["words"] = trace["lane"]["words_sha256"] = "b" * 64
    screen = STUBS.screen(workers)
    for pair in screen["pairs"].values():
        pair["mismatches"][0]["id"] = "private id"
    data = receipt.project(screen)
    pair = data["comparisons"]["staged"]
    assert not data["qualified"] and not pair["identity"] and pair["failed"] == ["identity"]
    assert pair["mismatches"] == 1 and pair["mismatch_counts"]["words"] == 1
    assert data["arms"]["early"]["deadlines"] == 392
    assert "private id" not in json.dumps(data)


def test_new_anterior_stalls_are_not_offset_by_recoveries():
    workers = STUBS.panel()
    STUBS.late(STUBS.trial(workers), 11, 80_000_500)
    data = receipt.project(STUBS.screen(workers))
    pair = data["comparisons"]["staged"]
    assert pair["new_misses"] == 1 and pair["misses_delta"] == -14
    assert data["arms"]["early"]["ready_by_scheduled_demand_min"] == 14
    assert data["arms"]["early"]["ready_by_consumption"] == 15
    assert {"anterior", "new_anterior"} <= set(pair["failed"])
    assert not data["qualified"]


@pytest.mark.parametrize("change", [
    "denominator", "packets", "workers", "cpu", "endpoint", "paired", "new", "gate", "decision",
    "native", "arm", "turn", "scope", "substitution", "inconclusive", "mismatch", "positive", "assignment",
])
def test_receipt_cannot_change_a_measured_result(screen, change):
    local = deepcopy(screen)
    raw = local["aggregate"]["early"]
    pair = local["pairs"]["staged"]
    if change == "denominator":
        raw["groups"]["eligible"]["n"] = 14
    elif change == "packets":
        raw["packet_ns"]["completion"]["n"] = 392
    elif change == "workers":
        raw["workers"]["cpu_ns"]["total"] += 1
    elif change == "cpu":
        raw["ns"]["owner_cpu"]["total"] += 1
    elif change == "endpoint":
        raw["ns"]["eof_recognition"]["p50"] = float("nan")
    elif change == "paired":
        pair["delta_ns"]["turn_cpu"][0] += 1
    elif change == "new":
        pair["groups"]["eligible"]["delta"]["new_misses"] += 1
    elif change == "gate":
        pair["gates"]["either"] = False
    elif change == "decision":
        local["qualified"] = False
    elif change == "native":
        raw["events"]["committed"] -= 1
    elif change == "arm":
        del local["aggregate"]["rebuilt"]
    elif change == "turn":
        local["turns"]["early"][0]["events"]["private"] = True
    elif change == "scope":
        local["promotion"] = True
    elif change == "substitution":
        local["substitution"] = False
    elif change == "inconclusive":
        local["inconclusive"] = True
    elif change == "mismatch":
        pair["mismatches"] = [{"different": ["words"], "valid": [True, True]}]
    elif change == "positive":
        pair["positive_denominator"] = False
    else:
        pair["groups"]["anterior"]["by_clip"][0]["misses"] += 1
    with pytest.raises(ValueError):
        receipt.project(local)


def test_wire_receipt_cannot_change_replay_or_hash():
    fake = {"recomputed_from_packet_receipts": True, "inference": False, "asr_sha256": "a" * 64, "qualified": True}
    receipt.confirm(fake, "a" * 64, True)
    for change in ({"inference": True}, {"recomputed_from_packet_receipts": False}, {"asr_sha256": "b" * 64},
                   {"qualified": False}):
        with pytest.raises(ValueError):
            receipt.confirm(fake | change, "a" * 64, True)

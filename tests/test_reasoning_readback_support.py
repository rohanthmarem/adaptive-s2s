import hashlib
import io
import json
from dataclasses import replace
from zipfile import ZipFile

import pytest

from scripts import reasoning_readback_inventory as inv
from scripts import reasoning_readback_lock as lock
from scripts import reasoning_readback_support as support


def pair(speaker, code, index=1):
    return [inv.Row(speaker, cond, code, (block, index, 1), True, True)
            for cond, block in (("p", 1), ("l", 2))]


def tracks(start=0.2, stop=1.2):
    return {"phonetic": [{"phone": "SIL_S", "offset": 0, "duration": start},
                         {"phone": "K", "offset": start, "duration": stop - start},
                         {"phone": "sil", "offset": stop, "duration": 0.2}]}


def test_inherited_budget_and_source_registry():
    cfg, original = support.registration()
    assert cfg["budget"]["train"] == [36, 34, 6, 216]
    assert cfg["budget"]["held"] == [18, 18, 4, 72]
    assert original["population"]["speakers"] == 54
    assert not cfg["audio"] and not cfg["inference"]
    assert cfg["evidence"]["independent_confirmation_of_actual_words"] is False
    assert len(lock.sources("support")) == 64


def test_refusal_bound_to_original_initial_stamp():
    identity = {"previous": "pinned"}
    start = {**identity, "start": "time", "pass": False}
    evidence = {"pass": False, "stop": ["capacity"], "audio_accessed": False,
                "selection": False, "predictions": 0}
    record = {**start, "attempt": hashlib.sha256(lock.encoded(start)).hexdigest(), "metrics": evidence}
    support.require_refusal(record, identity, evidence)
    for changes in ({"attempt": "changed"}, {"pass": True}, {"previous": "unbound"},
                    {"metrics": {**evidence, "predictions": 1}}):
        with pytest.raises(lock.Stop, match="invalid_refusal"):
            support.require_refusal({**record, **changes}, identity, evidence)


def test_no_rekeying_or_alias_recovery():
    row = {"spkr": "s7", "cond": "p", "block": "1", "index": "1", "subindex": "1",
           "status": "CORRECT", "utterance": "bbaf0n", "transcription": "-"}
    wrong = {**row, "cond": "l", "block": "2", "status": "wrong", "transcription": "bbaf2p - lwif8s"}
    with ZipFile(io.BytesIO(), "w") as archive:
        archive.writestr("s7.json", json.dumps([row, wrong]))
        rows, aliases, flags = inv.records(archive, lock.members(archive, "json"), {7})
    assert [r.target for r in rows] == ["bbafzn", "bbafzn"]
    assert aliases == {"bbaf2p", "lwif8s"} and flags == {"correct_dash": 1, "other_explicit": 1}
    rows.extend(pair(7, "bbaf2p", 2))
    clocks = {r.key: "eligible" for r in rows}
    valid, _, _, report = inv.screen(rows, clocks, aliases, {7}, 40)
    assert not valid[7]
    assert report["pair_loss_all_reasons"] == {"nonqualifying_flag": 1, "alternative_alias": 1}
    assert "bbaf" not in json.dumps(report)


def test_clock_excludes_contamination_without_using_phone_as_a_word():
    cfg = {"mono_hz": 16000, "samples_per_tick": 320, "speech_s": [0.5, 5.0],
           "margin_samples_each": 3200, "background_samples_each": 1024}
    assert inv.clock_status(tracks(), cfg) == "eligible"
    assert inv.clock_status(tracks(start=0.02), cfg) == "edge_contamination"
    assert inv.clock_status(tracks(stop=0.69), cfg) == "core_length"
    track = tracks()
    track["phonetic"][1]["phone"] = "indecipherable"
    assert inv.clock_status(track, cfg) == "eligible"
    track["phonetic"][1]["offset"] -= 2 / 16000
    assert inv.clock_status(track, cfg) == "overlap"
    track["phonetic"][1]["duration"] = float("nan")
    assert inv.clock_status(track, cfg) == "nonfinite_clock"


def test_exact_key_collisions_and_orphans_are_not_paired():
    rows = pair(2, "bbaf2n") + pair(2, "bbaf3n", 2) + pair(2, "bbaf4n", 3)
    rows.append(replace(rows[1], position=(2, 10, 1)))
    clocks = {r.key: "eligible" for r in rows}
    del clocks[rows[2].key]
    clocks[2, "l", "bbax1a"] = "eligible"
    valid, _, _, report = inv.screen(rows, clocks, set(), {2}, 40)
    assert valid == {2: {"bbaf4n"}}
    assert report["metadata_only"] == report["alignment_only"] == 1
    assert report["pair_loss_all_reasons"] == {"alignment_missing": 1, "incomplete_or_duplicate_take": 1}
    rows.append(replace(rows[0], target=None, position=rows[4].position))
    valid, _, _, report = inv.screen(rows, clocks, set(), {2}, 40)
    assert not valid[2] and report["malformed_targets"] == 1
    assert report["duplicate_position_rows"] == 2


def test_components_precede_exclusions_and_close_transitively():
    x = set(range(50))
    y = set(range(10, 60))
    z = set(range(20, 70))
    groups, histogram = inv.components({2: x, 9: y, 11: z, 55: {1}}, 40)
    assert groups == {2: 2, 9: 2, 11: 2, 55: 55}
    assert histogram["40"] == 2 and histogram["30"] == 1
    rows = pair(2, "bbaf2n") + pair(9, "bbaf2n")
    rows[0] = replace(rows[0], flagged_correct=False)
    clocks = {row.key: "eligible" for row in rows}
    valid, _, _, report = inv.screen(rows, clocks, set(), {2, 9}, 40)
    assert valid == {2: set(), 9: set()}
    assert report["pair_loss_all_reasons"]["cross_list_command"] == 2


def test_original_speaker_limit_no_replacement_unequal_and_shared_lists():
    _, original = support.registration()
    groups = {s: s for s in range(2, 56)}
    groups.update({7: 3, 8: 4})
    roles, forced = support.assignment(groups, original["population"])
    assert forced == 8
    assert all(roles[s] == "train" for s in (3, 4, 7, 8, 6, 29, 25, 26))
    commands = {s: {f"{group}-{n}" for n in range(50)} for s, group in groups.items()}
    feasible = support.capacity(commands, groups, original, 35)
    assert feasible["original_quota_feasible"] and feasible["after_exclusions"] == 2700
    held = [s for s, role in roles.items() if role == "held"]
    for speaker, count in zip(held, (34, 35)):
        commands[speaker] = set(sorted(commands[speaker])[:count])
    result = support.capacity(commands, groups, original, 35)
    assert result["nominal_speakers"] == 54 and result["nominal_pairs"] == 2700
    assert result["splits"]["held"]["assigned_before_exclusion"] == 18
    assert result["splits"]["held"]["provisional_capacity"]["pairs"] == 68
    assert result["splits"]["held"]["below_35"] == 1
    assert result["splits"]["held"]["pairs_removed_with_speakers"] == 34
    assert result["lost_vs_nominal"] == 65 and not result["original_quota_feasible"]
    assert "held_speakers_shortfall" in result["structural_failures"]

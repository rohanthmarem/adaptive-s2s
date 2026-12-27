import numpy as np
import pytest

from scripts import v6_intonation_probe as study


def test_separate_requirements_for_pitch_and_learned_signal():
    result = {
        "small_mix_vs_pq": {"both": {"difference": 0.05, "ci95": [0.01, 0.09]}},
        "small_mix_vs_pitch": {"both": {"ci95": [0.0001, 0.11]}},
    }
    readers = {s: {"small_mix": {"both": 82}, "pq": {"both": 69}} for s in study.ps.SPEAKERS}
    assert all(study.requirements(readers, result).values())
    result["small_mix_vs_pitch"]["both"]["ci95"][0] = 0.0
    criteria = study.requirements(readers, result)
    assert criteria["packet_improved"] and not criteria["credit_learned"]
    readers[study.ps.SPEAKERS[-1]]["pq"]["both"] = 90
    assert not study.requirements(readers, result)["packet_improved"]
    readers[study.ps.SPEAKERS[-1]]["pq"]["both"] = 82
    result["small_mix_vs_pq"]["both"]["difference"] = 0.04999999
    assert not study.requirements(readers, result)["packet_improved"]


def test_provenance_binds_input_source_model_and_protocol_before_scoring():
    stamp = {"source": "a", "inputs": "b"}
    complete = {arm: {reader: {} for reader in study.ps.SPEAKERS} for arm in study.ARMS}
    lock = {"stamp": stamp, "fits": complete}
    study.validate(lock, stamp, "fits")
    with pytest.raises(ValueError):
        study.validate(lock, stamp | {"inputs": "c"}, "fits")
    with pytest.raises(ValueError):
        study.validate(lock, stamp, "files")
    with pytest.raises(ValueError):
        study.validate(lock | {"fits": complete | {"novel": {}}}, stamp, "fits")
    complete["pitch"].pop(study.ps.SPEAKERS[0])
    with pytest.raises(ValueError):
        study.validate(lock, stamp, "fits")


def test_selection_uses_order_then_earlier_epoch_to_break_ties():
    curve = [
        {"macro_f1": 0.72, "ordered": 0.67},
        {"macro_f1": 0.72, "ordered": 0.69},
        {"macro_f1": 0.72, "ordered": 0.69},
    ]
    record = {"epoch": 2, "curve": curve}
    study.verify_rank(record, (0.72, 0.69, -2), 3)
    for rank in ((0.72, 0.67, -1), (0.72, 0.69, -3), (0.73, 0.69, -2)):
        with pytest.raises(ValueError):
            study.verify_rank(record | {"epoch": -rank[-1]}, rank, 3)
    with pytest.raises(ValueError):
        study.verify_rank(record, (0.72, 0.69, -2), 4)
    residual = curve[:-1] + [{"macro_f1": np.nan, "ordered": 0.0}]
    with pytest.raises(ValueError):
        study.verify_rank(record | {"curve": residual}, (0.72, 0.69, -2), 3)

import json
import math

import numpy as np
import pytest
import torch

from inkling_duplex.tone_branch import ToneBranch
from scripts.v6_tone_branch_replay import replay


STOP, END = 248046, 248044
LIMIT = math.log(2)


def sites(shape):
    valid = np.zeros((*shape, 4), dtype=bool)
    valid[..., 0] = True
    return {
        "step": np.full(shape, -1, dtype=np.int64),
        "valid": valid,
        "ids": np.full(valid.shape, -1, dtype=np.int64),
        "logp": np.zeros(valid.shape),
        "hidden": np.zeros((*shape, 1024), dtype=np.float16),
        "embeddings": np.zeros((*shape, 4, 1024), dtype=np.float16),
        "branch_delta": np.zeros(valid.shape),
        "rotated_delta": np.zeros(valid.shape),
    }


def pivot(table, index, step, mass=0.4):
    table["step"][index] = step
    table["valid"][index][..., 1] = True
    table["ids"][index][..., :2] = (9, 5)
    table["logp"][index][..., :2] = np.log([0.5, mass])
    table["hidden"][index][..., 0] = 1
    table["embeddings"][index][..., 0, 0] = 1
    table["embeddings"][index][..., 1, 1] = 1
    table["branch_delta"][index][..., 1] = LIMIT if index[1] == 0 else -LIMIT


def controller(active):
    model = ToneBranch().eval().requires_grad_(False)
    model.state.zero_()
    model.token.zero_()
    model.state[0, 0] = model.token[0, 1] = 1 / 32
    model.code[0, 0] = 10 if active else 0
    return model


@pytest.fixture
def packet():
    targets = np.full((73, 4, 192), -1, dtype=np.int64)
    targets[..., :3] = [[42, 9, STOP], [42, 5, STOP], [42, 6, STOP], [42, STOP, -1]]
    token = np.zeros((73, 4, 4, 192), dtype=np.float32)
    token[:] = np.where(targets[:, None] == -1, 0, -2)
    token[0, :2, :, 1] = np.log([0.5, 0.4, 0.05, 0.04])
    teacher = sites((73, 4, 4))
    teacher["lengths"] = (targets >= 0).sum(-1)
    teacher["slot"] = np.full((73, 4, 4), -1, dtype=np.int64)
    teacher["anchor"] = (token.sum(-1) / teacher["lengths"][:, None]).astype(np.float32)
    for arm in ("context", "branch", "rotated"):
        teacher[arm] = teacher["anchor"].astype(np.float64)
    for code, factor in enumerate((2, 0.5)):
        pivot(teacher, (0, code), 1)
        teacher["slot"][0, code] = (0, 1, -1, -1)
        change = np.log([1, factor, 1, 1]) - math.log(0.6 + 0.4 * factor)
        teacher["branch"][0, code] += change / teacher["lengths"][0]

    paths = sites((73, 4))
    context = np.full_like(targets, -1)
    context[..., 0] = STOP
    context[0, :2, :4] = [42, 9, 7, STOP]
    context[1, 0, :9] = [11] * 7 + [9, END]
    context[1, 1, :2] = [9, STOP]
    context[3, :2] = 17
    context[3, 1, -1] = STOP
    pivot(paths, (0, 0), 1)
    pivot(paths, (0, 1), 1)
    pivot(paths, (1, 0), 7, mass=0.25)
    pivot(paths, (1, 1), 0)
    paths["context"] = context
    for arm in ("branch", "rotated"):
        paths[arm] = context.copy()
        paths[arm + "_choices"] = np.zeros((73, 4), dtype=np.int64)
    paths["branch_choices"][:2, 0] = 1
    paths["branch"][0, 0, :4] = [42, 5, END, -1]
    paths["branch"][1, 0, 7] = 5
    return {
        "teacher": teacher,
        "paths": paths,
        "reference": {"token_logp": token, "generated": context.copy()},
        "targets": targets,
        "models": {"branch": controller(True), "rotated": controller(False)},
        "stops": [STOP, END],
    }


def test_blind_replay_preserves_cap_empty_outside_stop_and_tied_choices(packet):
    for table in ("teacher", "paths", "reference"):
        for x in packet[table].values():
            x.flags.writeable = False
    packet["targets"].flags.writeable = False
    result = replay(**packet)
    json.dumps(result, allow_nan=False)
    assert result["queries"] == 73
    assert result["paths"] == 876
    assert result["teacher"]["rows"] == 1168
    assert result["teacher"]["eligible"] == 8
    assert result["teacher"]["outside_gold"] == 4
    assert result["teacher"]["mean_max_abs"] < 1e-6
    assert result["teacher"]["candidate_max_abs"] < 1e-6
    assert result["rollout"]["rows"] == 292
    assert result["rollout"]["eligible_by_step"] == [1, 2, 0, 0, 0, 0, 0, 1]
    assert result["arms"]["branch"]["changed"] == 2
    assert result["arms"]["rotated"]["changed"] == 0
    assert result["arms"]["branch"]["stored_mean_max_abs"] < 1e-12
    assert result["arms"]["branch"]["teacher_delta_max_abs"] == 0
    assert result["arms"]["rotated"]["path_delta_max_abs"] == 0


def test_all_virtual_sites_are_preserved(packet):
    for table in ("teacher", "paths"):
        data = packet[table]
        data.update(sites(data["step"].shape))
        for arm in ("branch", "rotated"):
            data[arm] = data["context"].copy()
    packet["teacher"]["slot"].fill(-1)
    packet["paths"]["branch_choices"].fill(0)
    result = replay(**packet)
    assert result["teacher"]["eligible"] == result["rollout"]["eligible"] == 0
    assert result["teacher"]["candidate_max_abs"] == 0
    assert result["arms"]["branch"]["changed"] == 0


def test_last_of_four_ordinary_candidates_can_win(packet):
    paths = packet["paths"]
    i = (4, 0)
    paths["step"][i] = 0
    paths["valid"][i] = True
    paths["ids"][i] = (9, 8, 7, 5)
    paths["logp"][i] = np.log([0.30, 0.25, 0.20, 0.16])
    paths["hidden"][i][0] = 1
    paths["embeddings"][i][np.arange(4), [0, 2, 3, 1]] = 1
    paths["branch_delta"][i][3] = LIMIT
    paths["branch_choices"][i] = 3
    paths["branch"][i][:2] = [5, STOP]
    for row in (paths["context"], paths["rotated"], packet["reference"]["generated"]):
        row[i][:2] = [9, END]
    result = replay(**packet)
    assert result["arms"]["branch"]["changed"] == 3
    assert result["rollout"]["alternatives"] == 7


@pytest.mark.parametrize("table", ["teacher", "paths", "reference", "models"])
def test_unknown_fields_fail_closed(packet, table):
    packet[table]["extra"] = np.zeros(1)
    with pytest.raises(ValueError):
        replay(**packet)


@pytest.mark.parametrize(
    "table,field,index,value",
    [
        ("teacher", "anchor", (0, 1, 2), np.nan),
        ("teacher", "lengths", (0, 0), 2),
        ("teacher", "context", (0, 1, 2), -3),
        ("teacher", "slot", (0, 0, 1), 0),
        ("teacher", "slot", (0, 0, 3), 1),
        ("teacher", "step", (0, 0, 3), 2),
        ("teacher", "hidden", (0, 1, 2, 1), 1),
        ("teacher", "embeddings", (0, 0, 0, 0, 2), 1),
        ("teacher", "branch_delta", (0, 0, 1, 0), 1e-9),
        ("teacher", "rotated_delta", (0, 0, 1, 2), 1e-9),
        ("teacher", "branch", (0, 0, 1), -0.8),
        ("teacher", "rotated", (0, 1, 1), -0.8),
        ("teacher", "branch", (2, 1, 1), np.nextafter(-2.0, 0.0)),
        ("reference", "generated", (0, 0, 2), 10),
        ("reference", "token_logp", (0, 0, 0, 4), -0.01),
        ("reference", "token_logp", (0, 0, 0, 0), 0.1),
        ("reference", "token_logp", (0, 0, 0, 2), -3),
        ("paths", "step", (1, 0), 8),
        ("paths", "ids", (0, 0, 0), STOP),
        ("paths", "ids", (0, 0, 1), 248045),
        ("paths", "ids", (0, 0, 1), 9),
        ("paths", "logp", (0, 0, 0), 0),
        ("paths", "logp", (0, 0, 1), -2),
        ("paths", "logp", (0, 0, 1), math.log(0.5)),
        ("paths", "valid", (0, 0, 3), True),
        ("paths", "hidden", (2, 0, 1), 1),
        ("paths", "embeddings", (0, 0, 1, 2), np.inf),
        ("paths", "embeddings", (0, 0, 1, 2), 1),
        ("paths", "branch_delta", (0, 0, 1), LIMIT + 1e-9),
        ("paths", "branch_delta", (2, 0, 0), 1e-9),
        ("paths", "branch_choices", (0, 0), -1),
        ("paths", "rotated_choices", (2, 0), 1),
        ("paths", "branch", (0, 0, 0), 11),
        ("paths", "branch", (0, 0, 1), 9),
        ("paths", "branch", (0, 1, 2), 18),
        ("paths", "branch", (0, 0, 3), 18),
        ("paths", "rotated", (0, 1, 2), 18),
        ("paths", "rotated", (3, 0, 100), 248320),
        ("paths", "rotated", (3, 0, 191), -1),
        ("paths", "rotated", (2, 0, 0), END),
    ],
)
def test_rejects_invalid_exports(packet, table, field, index, value):
    packet[table][field][index] = value
    with pytest.raises(ValueError):
        replay(**packet)


@pytest.mark.parametrize("which", ["missing", "dtype", "shape", "mask", "stops", "id", "target"])
def test_strict_numeric_schema(packet, which):
    if which == "missing":
        del packet["paths"]["branch_delta"]
    elif which == "dtype":
        packet["teacher"]["anchor"] = packet["teacher"]["anchor"].astype(np.float64)
    elif which == "shape":
        packet["reference"]["token_logp"] = packet["reference"]["token_logp"][:-1]
    elif which == "mask":
        packet["targets"] = np.ma.asarray(packet["targets"])
    elif which == "stops":
        packet["stops"].reverse()
    elif which == "id":
        packet["targets"][1, 0, 0] = 248045
    else:
        packet["targets"][0, [1, 2]] = packet["targets"][0, [2, 1]]
    with pytest.raises(ValueError):
        replay(**packet)


def test_copied_anchor_and_reference_must_agree_at_candidate_not_just_mean(packet):
    lp = packet["reference"]["token_logp"][0, 0, 0]
    lp[1] -= 0.01
    lp[0] += 0.01
    with pytest.raises(ValueError):
        replay(**packet)


def test_outside_target_cannot_exceed_residual_mass(packet):
    lp = packet["reference"]["token_logp"][0, 0, 2]
    lp[1] += math.log(4)
    lp[0] -= math.log(4)
    with pytest.raises(ValueError):
        replay(**packet)


def test_frozen_reference_alone_does_not_authorize_a_wrong_winner(packet):
    for name in ("context", "rotated"):
        packet["paths"][name][0, 0, 1] = 6
    packet["reference"]["generated"][0, 0, 1] = 6
    with pytest.raises(ValueError):
        replay(**packet)


def test_outside_gold_including_stop_still_requires_normalization(packet):
    teacher = packet["teacher"]
    teacher["branch"][0, 0, 3] = teacher["context"][0, 0, 3]
    with pytest.raises(ValueError):
        replay(**packet)


def test_identical_interventions_cannot_diverge_in_the_suffix(packet):
    paths = packet["paths"]
    for suffix in ("", "_choices", "_delta"):
        paths["rotated" + suffix] = paths["branch" + suffix].copy()
    paths["rotated"][1, 0, 8] = STOP
    packet["models"]["rotated"] = controller(True)
    for suffix in ("", "_delta"):
        packet["teacher"]["rotated" + suffix] = packet["teacher"]["branch" + suffix].copy()
    with pytest.raises(ValueError):
        replay(**packet)


@pytest.mark.parametrize("arm", ["branch", "rotated"])
def test_requires_frozen_finite_cpu_models(packet, arm):
    model = packet["models"][arm]
    model.train()
    with pytest.raises(ValueError):
        replay(**packet)
    model.eval().requires_grad_(True)
    with pytest.raises(ValueError):
        replay(**packet)
    model.requires_grad_(False).code[1, 2] = float("nan")
    with pytest.raises(ValueError):
        replay(**packet)


def test_controller_replay_checks_both_error_and_exact_choice(packet):
    paths = packet["paths"]
    paths["branch_delta"][0, 0, 1] -= 0.00009
    assert replay(**packet)["arms"]["branch"]["path_delta_max_abs"] == pytest.approx(0.00009)
    paths["branch_delta"][0, 0, 1] -= 0.00002
    with pytest.raises(ValueError):
        replay(**packet)
    paths["branch_delta"][0, 0, 1] = LIMIT
    paths["branch_delta"][1, 0, 1] -= 1e-7
    paths["branch_choices"][1, 0] = 0
    paths["branch"][1, 0] = paths["context"][1, 0]
    with pytest.raises(ValueError):
        replay(**packet)


def test_correlated_teacher_tampering_needs_independent_controller_replay(packet):
    teacher = packet["teacher"]
    teacher["branch_delta"][0, 0] = 0
    teacher["branch"][0, 0] = teacher["context"][0, 0]
    with pytest.raises(ValueError):
        replay(**packet)

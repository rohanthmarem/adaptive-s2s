import numpy as np
import pytest

from scripts import v6_mapped_listener as study


@pytest.fixture
def case():
    rng = np.random.default_rng(12)
    ref = rng.normal(size=(2, 960)).astype("f")
    scores = rng.normal(size=(2, 3, 8)).astype("f")
    return scores.copy(), scores, ref.copy(), ref, [[26.1, 31.6], [34.0, 30.2]]


def test_batch_and_stream_same_shape_identity(case):
    info = study.summary(case)
    assert info["pass"] and info["comparisons"] == info["top1"] == 6
    assert info["ticks"] == [2, 2]
    assert info["time"]["misses"] == 0


@pytest.mark.parametrize("problem", ["slow", "features", "scores", "label"])
def test_separate_latency_score_and_feature_gates(case, problem):
    _, scores, _, vectors, tracks = case
    if problem == "slow":
        tracks[0][:] = tracks[1][:] = [80.0, 80.0]
    if problem == "features":
        vectors[:] += 0.0011
    if problem == "scores":
        scores[:] += 0.051
    if problem == "label":
        case[0][0, 0, :] = scores[0, 0, :] = 0
        scores[0, 0, 5] = 0.001
    assert not study.summary(case)["pass"]


@pytest.mark.parametrize(
    "problem",
    ["width", "NaN", "duration", "empty", "precision", "input", "axes", "batch"],
)
def test_invalid_trace_data_fails_closed(case, problem):
    args = list(case)
    if problem == "width":
        args[3] = args[3][:, :1]
    if problem == "NaN":
        args[1][0, 0, 1] = np.nan
    if problem == "duration":
        args[-1][0][0] = 0.0
    if problem == "empty":
        args[-1][0] = []
    if problem == "precision":
        args[3] = args[3].astype("d")
    if problem == "input":
        args[2][1, 2] = np.inf
    if problem == "axes":
        args[1] = args[1].transpose(0, 2, 1)
    if problem == "batch":
        args[0] = args[0][:1]
    with pytest.raises(ValueError):
        study.summary(tuple(args))


@pytest.mark.parametrize(
    "field", ["stream", "live_vectors", "reference_vectors", "batched"]
)
def test_gate_includes_prior_immutable_controls(case, field):
    info = study.summary(case)
    control = {"corpora": {"all": info}}
    assert study.matches(control, control)
    changed = info | {"sha": info["sha"] | {field: "0" * 64}}
    assert not study.matches({"corpora": {"all": changed}}, control)


def test_merged_tick_errors_keep_corpus_denominators(case):
    a, b, c, d, _ = case
    second = (a[:1], b[:1], c[:1], d[:1], [[91.25]])
    result = study.summary(study.merge([case, second]))
    assert result["comparisons"] == 9
    assert result["time"]["ticks"] == 5 and result["time"]["misses"] == 1
    assert result["ticks"] == [2, 2, 1]
    assert not result["pass"]


def test_pcm_proof_cannot_reorder_or_retime():
    pcm = np.arange(1280, dtype="f")
    values = [pcm, pcm[::-1].copy()]
    signature = study.wave_id(values, [1, 1])
    assert signature != study.wave_id(values[::-1], [1, 1])
    with pytest.raises(ValueError):
        study.wave_id(values, [2, 1])
    with pytest.raises(ValueError):
        study.wave_id(values, [1])
    with pytest.raises(ValueError):
        study.wave_id([pcm.astype("d")], [1])


def test_reject_second_capture_before_time_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    study.begin("gated", "b" * 64)
    with pytest.raises(FileExistsError):
        study.begin("gated", "b" * 64)

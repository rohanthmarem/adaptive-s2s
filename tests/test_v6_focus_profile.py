import numpy as np
import pytest

from adaptive_s2s.focus_cue import FocusCue
from adaptive_s2s.word_focus import WordFocus
from scripts.v6_focus_profile import Dataset, calibrate, observed, save_profiles
from scripts.v6_libri_score import affine, moment
from scripts.v6_listener_calibrate import CONFIG, folds, split_stats, threshold
from scripts.v6_listener_focus import FIT, PRIMARY, scores


def mock_data():
    rng = np.random.default_rng(7)
    result = {}
    for r in range(11):
        x = rng.normal(0, 1, (99, 19)).astype(np.float32)
        y = (x[:, 14] > 0.7).astype(np.float32)
        keep = rng.random(99) > 0.1
        result[str(r)] = (x, keep, y, np.full(33, 3, dtype=np.int32))
    return result


def fit_excluding(data, skip):
    total = sum(moment(x, y) for name, (x, _, y, _) in data.items() if name not in skip)
    w, b = affine(total, FIT["penalty"])
    return WordFocus(
        2, w * FIT["slope"], (b - FIT["center"]) * FIT["slope"], FIT["lag"]
    )


def test_reader_split_uses_out_of_sample_calls_with_nested_thresholds():
    data = mock_data()
    head, report = calibrate(Dataset(list(data), data.__getitem__))
    test = fit_excluding(data, set())
    np.testing.assert_array_equal(head[PRIMARY].weights, test.weights)
    assert head["timing"].weights[11:].tolist() == [0.0] * 8
    groups = folds(list(data))
    held = [[] for _ in groups]

    def gaps(model, names):
        result = []
        for r in names:
            x, mask, y, size = data[r]
            result.extend(t[0] for t in split_stats(y, size, scores(model, x, mask)))
        return result

    for i, names in enumerate(groups):
        held[i] = gaps(fit_excluding(data, names), names)
        inner = np.concatenate(
            [
                gaps(fit_excluding(data, names + other), other)
                for other in groups
                if other != names
            ]
        )
        for key, rate in CONFIG["rates"].items():
            assert report["held_cuts"][i][key] == threshold(inner, rate)
    for key, rate in CONFIG["rates"].items():
        assert report["deploy_cuts"][key] == threshold(np.concatenate(held), rate)
        assert report["outer"][key]["turns"] == 363


def test_mask_depends_only_on_source_times():
    table = {
        "a": {"words": [["yes", 0, 0.12], ["ok", 0.12, 0.42], ["no", 0.72, 0.81]]},
        "b": {"words": [["yes", 0, 0.08]]},
    }
    keep = observed(["a", "b"], table, np.array([36, 8]))
    assert keep.tolist() == [True, True, False, False]
    with pytest.raises(ValueError):
        observed(["a", "b"], table, np.array([36]))
    with pytest.raises(ValueError):
        observed(["a", "b"], table, np.array([36, 11]))


def test_output_bound_to_graph_checksum_and_head(tmp_path):
    data = mock_data()
    heads, report = calibrate(Dataset(list(data), data.__getitem__))
    graph = tmp_path / "graph"
    graph.mkdir()
    (graph / "ticks.onnx").write_bytes(b"alpha")
    path = tmp_path / "heads"
    stamps = save_profiles(graph, path, heads, report)
    for key, cut in report["deploy_cuts"].items():
        cue = FocusCue.load(path / f"{key}.json", graph)
        assert cue.threshold == cut and len(stamps[f"{key}.json"]) == 64
    (graph / "ticks.onnx").write_bytes(b"gamma")
    with pytest.raises(ValueError):
        FocusCue.load(path / "expanded.json", graph)
    (graph / "ticks.onnx").write_bytes(b"alpha")
    (path / "focus.npz").write_bytes((path / "timing.npz").read_bytes())
    with pytest.raises(ValueError):
        FocusCue.load(path / "expanded.json", graph)


@pytest.mark.parametrize(
    "error",
    ["not_bool", "no_geometry", "non_finite", "truncated", "bad_width", "shifted"],
)
def test_malformed_folds_rejected(error):
    data = mock_data()
    x, mask, y, size = data["3"]
    if error == "not_bool":
        mask = mask.astype(np.uint8)
    if error == "no_geometry":
        mask[:] = False
    if error == "non_finite":
        x[3, 1] = np.inf
    if error == "truncated":
        x = x[:-1]
    if error == "bad_width":
        x = x[:, :-1]
    if error == "shifted":
        size[0] += 1
    data["3"] = (x, mask, y, size)
    with pytest.raises(ValueError):
        calibrate(Dataset(list(data), data.__getitem__))

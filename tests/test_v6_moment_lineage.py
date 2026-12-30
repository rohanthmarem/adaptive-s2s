from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import v6_gated_lineage as lineage
from scripts import v6_moment_inference as dispatch


@pytest.fixture
def parents(monkeypatch):
    reference = {"fit": "reference_fit", "reader": "reader", "trajectory": ["s3", "s1"]}
    wide = reference | {"development": "wide_fit", "sources": {}}
    gated = reference | {"fit": "gated_fit", "baseline": "wide_predictions"}
    moment = {"metadata": {}, "models": {}}
    records = {
        "wide_predictions": wide,
        "gated_predictions": gated,
        "moment_fit": moment,
    }
    wide_reader = SimpleNamespace(
        PRED="wide_predictions",
        FIT="wide_fit",
        study=SimpleNamespace(ref=SimpleNamespace(inputs=lambda parts: reference)),
    )
    monkeypatch.setattr(lineage.pool, "existing", wide_reader)
    monkeypatch.setattr(lineage.pool, "FIT", "gated_fit")
    monkeypatch.setattr(lineage.pool, "PRED", "gated_predictions")
    monkeypatch.setattr(lineage.pool, "sha", str)
    monkeypatch.setattr(dispatch.fit, "FIT", Path("moment_fit"))
    monkeypatch.setattr(lineage, "committed", records.__getitem__)
    monkeypatch.setattr(dispatch, "committed", lambda path: records[str(path)])
    return wide, gated, moment


def test_capture_follows_the_intermediate_fit(parents):
    wide, gated, moment = parents
    stamp = dispatch.identities({}, moment)
    assert stamp["fit"] == "moment_fit"
    assert stamp["baseline"] == "gated_predictions"
    assert stamp["trajectory"] == gated["trajectory"]
    assert (wide["fit"], gated["fit"]) == ("reference_fit", "gated_fit")


@pytest.mark.parametrize(
    ("stage", "field"),
    [
        (0, "fit"),
        (0, "development"),
        (0, "trajectory"),
        (1, "fit"),
        (1, "baseline"),
        (1, "trajectory"),
        (1, "reader"),
        (2, "metadata"),
    ],
)
def test_capture_rejects_drift_at_each_generation(parents, stage, field):
    trained = {"metadata": {}, "models": {}}
    parents[stage][field] = "overwritten"
    with pytest.raises(ValueError):
        dispatch.identities({}, trained)

from __future__ import annotations

import hashlib
import json

import pytest

from scripts import run_v6_direction as worker

RUN = "8" * 32


def write(path, value):
    path.write_bytes(json.dumps(value, sort_keys=True).encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle(root):
    description = {"runner": "old", "files": {"x": "input"}, "study": worker.STUDY}
    source = write(root / "source.json", description)
    outputs = {}
    for arm in worker.PLAN["arms"]:
        path = root / f"{arm}.npz"
        outputs[path.name] = write(path, [arm])
    receipt = {"job": RUN, "source": source, "outputs": outputs}
    completed = write(root / "complete.json", receipt)
    return (
        description,
        receipt,
        {"job": RUN, "runner": "old", "source": source, "completion": completed},
    )


def test_inference_verifies_exact_outputs_without_a_trained_model(tmp_path):
    data, receipt, history = bundle(tmp_path)
    assert worker.download(tmp_path, RUN, data, None) == receipt
    current = data | {"runner": "new"}
    assert worker.download(tmp_path, RUN, current, history) == receipt
    assert current["runner"] == "new"


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "changed",
        "extra",
        "wrong",
        "path",
        "empty",
        "job",
        "source",
        "injected",
        "symlink",
    ],
)
def test_changed_inference_bundle_rejected(mutation, tmp_path):
    data, receipt, _ = bundle(tmp_path)
    outputs = receipt["outputs"]
    name = next(iter(outputs))
    if mutation == "missing":
        (tmp_path / name).unlink()
    if mutation == "changed":
        (tmp_path / name).write_bytes(b"tamper")
    if mutation == "extra":
        outputs["weights.pt"] = write(tmp_path / "weights.pt", [0])
    if mutation == "wrong":
        outputs[name] = "0" * 64
    if mutation == "path":
        outputs["../token.npz"] = outputs.pop(name)
    if mutation == "empty":
        receipt["outputs"] = {}
    if mutation == "job":
        receipt["job"] = "x"
    if mutation == "source":
        receipt["source"] = "other"
    if mutation == "injected":
        (tmp_path / "invalid.npz").write_bytes(b"x")
    if mutation == "symlink":
        (tmp_path / name).unlink()
        (tmp_path / name).symlink_to(tmp_path / "text.npz")
    write(tmp_path / "complete.json", receipt)
    with pytest.raises(ValueError):
        worker.download(tmp_path, RUN, data, None)


@pytest.mark.parametrize("key", ["job", "source", "runner", "completion", "files", "ignored"])
def test_archived_run_is_bound_to_exact_original_source_and_receipt(key, tmp_path):
    data, _, history = bundle(tmp_path)
    current = data | {"runner": "new"}
    if key == "files":
        current["files"] = {"xx": "wrong"}
    elif key == "ignored":
        history = None
    else:
        history[key] = "not-the-same"
    with pytest.raises(ValueError):
        worker.download(tmp_path, RUN, current, history)

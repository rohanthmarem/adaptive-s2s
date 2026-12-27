import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_slue_words as words


def test_resume_skips_immutable_transcripts_and_rejects_input_changes(tmp_path):
    path = tmp_path / "batch.json"
    marker = {"request": 21, "length": 4}
    values = ["yes", "no", "", "two"]
    calls = []

    def transcribe(x):
        calls.append(x)
        return values[x]

    with pytest.raises(RuntimeError):
        words.transcribe_part(path, marker, iter([0, 1]), transcribe)
    assert words.transcribe_part(path, marker, iter(range(4)), transcribe) == values
    assert calls == [0, 1, 2, 3]
    assert words.transcribe_part(path, marker, None, None) == values
    with pytest.raises(ValueError):
        words.transcribe_part(path, marker | {"request": 22}, None, None)
    x = json.loads(path.read_text())
    x["words"][0] = "changed"
    path.write_text(json.dumps(x))
    with pytest.raises(ValueError):
        words.transcribe_part(path, marker, None, None)


def test_logits_in_the_released_order_and_count_empty_outputs():
    token = SimpleNamespace(encode=lambda s: SimpleNamespace(ids=[0, 90, 2]))

    def run(_, feed):
        np.testing.assert_array_equal(feed["input_ids"], [[0, 90, 2]])
        np.testing.assert_array_equal(feed["attention_mask"], [[1, 1, 1]])
        return [np.array([[-0.9, 0.2, 1.6]])]

    model = SimpleNamespace(run=run)
    assert words.sentiment(model, token, "yup") == pytest.approx(2.5)
    assert words.sentiment(None, None, "  ") == 0


def test_ordered_word_control_refuses_unknown_tensors_and_tampering(tmp_path):
    from scripts import run_v6_slue_words as run

    task = {
        "job": "a" * 32,
        "batches": [{"ids": "x", "length": 2}, {"ids": "y", "length": 1}],
    }
    request = tmp_path / "request.json"
    request.write_text(json.dumps(task))
    for i, batch in enumerate(task["batches"]):
        words.transcribe_part(
            tmp_path / f"part_{i:03}.json", batch, range(batch["length"]), str
        )
    result = tmp_path / "scores.npy"
    np.save(result, np.array([1.0, -1.0, 2.0]))
    receipt = tmp_path / "complete.json"
    receipt.write_text(
        json.dumps(
            {
                "request": words.digest(request),
                "scores": words.digest(result),
                "words": words.stamp({}, ["0", "1", "0"]),
                "job": task["job"],
            }
        )
    )
    raw, scores, _ = run.validated(tmp_path, task)
    assert raw == ["0", "1", "0"]
    np.testing.assert_array_equal(scores, [1, -1, 2])
    with pytest.raises(ValueError):
        run.validated(tmp_path, task | {"job": "b" * 32})
    np.save(result, np.array([3.0, -1.0, 2.0]))
    with pytest.raises(ValueError):
        run.validated(tmp_path, task)


def test_model_control_uses_the_same_parameters_on_cpu_and_accelerator():
    model = SimpleNamespace(
        transcribe=lambda wave, **kw: (
            [
                SimpleNamespace(text=" " + str(kw["beam_size"])),
                SimpleNamespace(text=" ok"),
            ],
            None,
        )
    )
    assert words.decode(model, None, words.data.CFG["asr"]) == "1 ok"


def test_colab_asr_bootstraps_cuda_12_before_importing_whisper(tmp_path):
    from scripts.v6_slue_gpu import cuda_environment

    packages = {
        "nvidia-cublas-cu12": tmp_path / "blas",
        "nvidia-cudnn-cu12": tmp_path / "dnn",
    }

    def locate(name):
        return SimpleNamespace(locate_file=packages[name].joinpath)

    with pytest.raises(FileNotFoundError, match="libcublas.so.12"):
        cuda_environment({}, locate)
    libs = []
    for key, soname in (("cublas", "libcublas.so.12"), ("cudnn", "libcudnn.so.9")):
        path = packages[f"nvidia-{key}-cu12"] / "nvidia" / key / "lib"
        path.mkdir(parents=True)
        (path / soname).touch()
        libs.append(str(path))
    source = {"LD_LIBRARY_PATH": "/system", "CUDA_VISIBLE_DEVICES": "0"}
    result = cuda_environment(source, locate)
    assert result["LD_LIBRARY_PATH"].split(":") == libs + ["/system"]
    assert source["LD_LIBRARY_PATH"] == "/system"
    assert result["CUDA_VISIBLE_DEVICES"] == "0"

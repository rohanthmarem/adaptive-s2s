import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts import v6_crosswave_sweep as sweep


def actual(variant="pad"):
    return {
        "variant": variant,
        "device": "Tesla T4",
        "cuda": "13.0",
        "torch": "2.14.1+cu130",
        "comparisons": [[k, n, 256, 1e-9, 10.03] for k, n in sweep.SHAPES],
        "peak_bytes": 800 * 2**20,
    }


def log():
    return "\n".join(
        [
            "system",
            "sweep " + json.dumps(actual()),
            "sweep " + json.dumps(actual("diagnose")),
            "[colab] Session terminated.",
        ]
    )


def test_four_real_projections_across_all_row_sizes():
    result = sweep.parse(log())
    assert result["comparisons"] == 1024
    assert result["max_abs"] == 1e-9
    assert result["diagnostic"]["variant"] == "diagnose"
    assert result["passed"] is True


@pytest.mark.parametrize(
    "token,change",
    [
        ("pad", "old"),
        ("Tesla T4", "L4"),
        ("2.14.1+cu130", "2.10.1"),
        ("256", "255"),
        ("1e-09", "1e-6"),
        ("1e-09", "NaN"),
        ("1e-09", "-1e-7"),
        ("10.03", "false"),
        ("5120", "5112"),
        ("Session terminated.", "Uploading"),
        ("diagnose", "pad"),
        ("sweep ", ""),
        ("13.0", "bad"),
    ],
)
def test_missing_incomplete_or_changed_shape_is_vetoed(token, change):
    with pytest.raises(ValueError):
        sweep.parse(log().replace(token, change, 1))


def test_unaligned_diagnostic_is_separate():
    message = log().splitlines()
    message[2] = (
        'fault {"variant":"diagnose","stage":"multiply","m":56,"k":1280,"n":5120,"product":4,"exc":"AcceleratorError"}'
    )
    result = sweep.parse("\n".join(message))
    assert result["passed"] and result["diagnostic"]["m"] == 56
    with pytest.raises(ValueError):
        sweep.parse("\n".join(message).replace("diagnose", "pad"))
    with pytest.raises(ValueError):
        sweep.parse("\n".join(message).replace("56,", "57,"))


def test_upload_has_only_code_and_is_deterministic(tmp_path):
    left = tmp_path / "one.zip"
    right = tmp_path / "two.zip"
    digest = sweep.package(left)
    assert (
        digest == sweep.package(right) == hashlib.sha256(left.read_bytes()).hexdigest()
    )
    with ZipFile(left) as handle:
        assert set(handle.namelist()) == set(sweep.SOURCES)
        assert all(
            name.startswith("scripts/") and name.endswith(".py")
            for name in handle.namelist()
        )
        assert all(handle.read(k) == v.read_bytes() for k, v in sweep.SOURCES.items())
    with pytest.raises(FileExistsError):
        sweep.package(left)

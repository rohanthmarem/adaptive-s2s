from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from decode_live_asr_gamma.efficient import native


@pytest.mark.parametrize("delivered", [b"xyz", b"abc", b"xy"])
def test_source_download_requires_size_and_digest(tmp_path, monkeypatch, delivered):
    names = ("cpp-annote/src/community1_cpp_annote_embedded.cpp", "moonshine-tts/src/zipvoice-voices-data.cpp")
    expected = hashlib.sha256(b"xyz").hexdigest()
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{expected}\nsize 3\n"
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text(pointer)

    def fetch(*args, timeout):
        assert args[0] == "curl" and 0 < timeout <= 45
        assert f"/{native.SOURCE['commit']}/core/" in args[-1]
        Path(args[-2]).write_bytes(delivered)

    monkeypatch.setattr(native, "command", fetch)
    if delivered == b"xyz":
        assert native.resolve_sources(tmp_path) == {n: {"sha256": expected, "bytes": 3} for n in names}
        assert all((tmp_path / name).read_bytes() == delivered for name in names)
    else:
        with pytest.raises(ValueError, match="size or digest"):
            native.resolve_sources(tmp_path)
        assert all((tmp_path / name).read_text() == pointer for name in names)

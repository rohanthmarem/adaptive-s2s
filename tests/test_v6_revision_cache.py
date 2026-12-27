import hashlib
import json

import pytest

from scripts.v6_revision_cache import PrefixState, paired


class Server:
    def __init__(self):
        self.calls = []
        self.loaded = 5

    def post(self, url, *, json):
        self.calls.append((url, json))
        return self

    def raise_for_status(self):
        pass

    def json(self):
        url, fields = self.calls[-1]
        details = {"id_slot": 0, "filename": fields["filename"]}
        if url.endswith("=save"):
            return details | {"n_saved": 5, "n_written": 333}
        return details | {"n_restored": self.loaded, "n_read": 333}


def test_only_reuse_the_matching_session_header():
    http = Server()
    store = PrefixState(http, "http://127.0.0.1:18094", "warmup.bin")
    with pytest.raises(ValueError):
        store.restore("header plus words")
    assert not http.calls
    store.save("header ", 5)
    with pytest.raises(ValueError):
        store.restore("changing words")
    assert len(http.calls) == 1
    store.restore("header plus words")
    http.loaded -= 1
    with pytest.raises(ValueError):
        store.restore("header different words")


@pytest.mark.parametrize(
    "filename", ["untested", ".bin", "danger/slot.bin", "../slot.bin", "/tmp/slot.bin"]
)
def test_slot_storage_is_local_and_scoped(filename):
    with pytest.raises(ValueError):
        PrefixState(Server(), "http://127.0.0.1:18094", filename)
    with pytest.raises(ValueError):
        PrefixState(Server(), "http://example.com", "warmup.bin")


def sample(arm, i, text="ok"):
    return {
        "index": i,
        "arm": arm,
        "prompt": hashlib.sha256(json.dumps(i).encode()).hexdigest(),
        "output": text,
        "tokens": 2,
        "ttft_ms": 830 if arm == "cold" else 330,
        "cache_n": 0 if arm == "cold" else 143,
        "prompt_n": 181 if arm == "cold" else 38,
        "total_ms": 1040 if arm == "cold" else 590,
    }


def test_cache_cost_keeps_all_pairs_and_checks_identical_output():
    rows = [sample(arm, i) for i in range(3) for arm in ("cold", "restore")]
    result = paired(rows, 3, 143)
    assert result["output_identical"] == 3
    assert result["median_saved_ms"] == 500
    assert result["wins"] == 3
    changed = [*rows[:-1], sample("restore", 2, "new")]
    assert paired(changed, 3, 143)["output_identical"] == 2
    for bad in (
        rows[:-1],
        rows + [rows[0]],
        [*rows[:-1], dict(rows[-1], cache_n=0)],
        [*rows[:-1], dict(rows[-1], prompt="other")],
    ):
        with pytest.raises(ValueError):
            paired(bad, 3, 143)

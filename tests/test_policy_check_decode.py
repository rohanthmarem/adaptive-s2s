import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import policy_check_outcomes as outcomes

from inkling_duplex.llm import END, TEXT, THINKING


def fixture(out):
    examples = [
        {
            "id": "natural",
            "arm": arm,
            "action": "answer_check" if arm == "hidden" else "plain",
            "prompt": "question hint" if arm == "hidden" else "same text",
            "direct_reply": "",
        }
        for arm in outcomes.ARMS
    ]
    examples.append(
        {"id": "exact", "arm": "hidden", "action": "literal", "prompt": "", "direct_reply": "Ready."}
    )
    outcomes.write_lines(out / "requests.jsonl", examples)
    outcomes.write_lines(out / "labels.jsonl", [{"id": "natural", "group": "added_appeal"}])
    outcomes.write_json(
        out / "schedule.json",
        {
            "protocol_sha256": outcomes.digest(outcomes.PROTOCOL),
            "requests_sha256": outcomes.digest(out / "requests.jsonl"),
            "labels_sha256": outcomes.digest(out / "labels.jsonl"),
        },
    )
    return examples


def test_frozen_generation_uses_loopback_inkling_transport_and_no_response_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    jobs = fixture(tmp_path)
    args = [
        "policy_check_outcomes",
        "generate",
        "--out",
        str(tmp_path),
        "--url",
        "http://127.0.0.1:8091",
        "--model-id",
        "test-immutable",
        "--lora-id",
        "0",
    ]
    requests = []

    def respond(request):
        assert request.url.host == "127.0.0.1"
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [7]})
        assert request.url.path == "/completion"
        requests.append(body)
        answer = "Yes." if body["prompt"] == "question hint" else "Okay."
        parts = [THINKING, "private", TEXT, answer + END, "unused"]
        chunks = ["data: " + json.dumps({"content": p}) for p in parts]
        return httpx.Response(200, content="\n\n".join(chunks).encode())

    client = httpx.Client
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx, "Client", lambda **opts: client(transport=transport, **opts))
    monkeypatch.setattr(sys, "argv", args)
    outcomes.main()
    outcomes.main()
    outputs = outcomes.lines(tmp_path / "replies.jsonl")
    assert len(outputs) == len(jobs) and len(requests) == 2
    assert {r["prompt"] for r in requests} == {"same text", "question hint"}
    for body in requests:
        assert not {"id", "arm", "label", "group", "target"}.intersection(body)
        assert "added_appeal" not in json.dumps(body)
        assert body["temperature"] == 0 and body["n_predict"] == 56
        assert body["id_slot"] == 0 and body["lora"] == [{"id": 0, "scale": 1.0}]
    assert {o["reply"] for o in outputs} == {"Ready.", "Okay.", "Yes."}
    assert (tmp_path / "generation.json").exists() and not (tmp_path / "blind").exists()


@pytest.mark.parametrize(
    "bad", ["https://example.com", "http://127.0.0.1:7777@host", "http://localhost:99999"]
)
def test_generation_rejects_remote_services_and_unknown_local_addresses(tmp_path, monkeypatch, bad):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        ["policy_check_outcomes", "generate", "--url", bad, "--model-id", "fixture", "--out", str(tmp_path)],
    )
    with pytest.raises(SystemExit):
        outcomes.main()
    assert not (tmp_path / "generation.json").exists()

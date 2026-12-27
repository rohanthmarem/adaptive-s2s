import argparse
import http.client
import json
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_panel as panel
from scripts import policy_confidence_resume as recovery
from scripts import policy_confidence_signal as signal

MAX_LINE = 1 << 20


class SlotExpired(SystemExit):
    pass


class LocalServer:
    def __init__(self, port, deadline):
        if not 1024 <= port < 65536:
            raise ValueError("Expected local server port")
        self.port = port
        self.deadline = deadline

    def timeout(self):
        remaining = self.deadline - time.time() - 1
        if remaining < 1:
            raise SlotExpired("Decoder wall budget reached")
        return min(45.0, remaining)

    def connect(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout())

    def query(self, path, message=None):
        payload = panel.packed(message).encode() if message is not None else None
        with closing(self.connect()) as client:
            client.request("POST" if payload else "GET", path, payload, {"Content-Type": "application/json"})
            response = client.getresponse()
            if response.status != 200:
                raise RuntimeError("Local metadata request failed")
            return json.loads(response.read(MAX_LINE))

    def events(self, body):
        with closing(self.connect()) as client:
            client.request(
                "POST", "/completion", panel.packed(body).encode(), {"Content-Type": "application/json"}
            )
            response = client.getresponse()
            if response.status != 200:
                raise RuntimeError("Local completion failed")
            while True:
                if client.sock is not None:
                    client.sock.settimeout(self.timeout())
                line = response.readline(MAX_LINE + 1)
                if not line:
                    break
                if len(line) > MAX_LINE:
                    raise signal.InvalidSignal("oversized_event")
                if not line.strip() or line.startswith(b":"):
                    continue
                if not line.startswith(b"data: "):
                    raise signal.InvalidSignal("invalid_event")
                if line[6:].strip() == b"[DONE]":
                    break
                yield json.loads(line[6:])

    def markers(self):
        ids = {}
        for name in signal.MARKERS:
            body = {"content": name, "parse_special": True, "add_special": False}
            encoded = self.query("/tokenize", body)["tokens"]
            if len(encoded) != 1:
                raise signal.InvalidSignal("marker_tokenization")
            ids[name] = encoded[0]
        signal.checked_markers(ids)
        return ids


def adapter_identity(adapters, requested, expected_file):
    if not isinstance(adapters, list) or len(adapters) != 1:
        raise ValueError("Expected a single paired adapter")
    current = adapters[0]
    if current.get("id") != 0 or Path(current.get("path", "")).name != expected_file:
        raise ValueError("Unexpected paired adapter")
    if requested is None:
        scale = current.get("scale")
    elif len(requested) == 1 and requested[0].get("id") == 0:
        scale = requested[0].get("scale")
    else:
        raise ValueError("Unexpected adapter request")
    if type(scale) not in (int, float) or not 0 < scale < float("inf"):
        raise ValueError("Expected an active paired adapter")
    return {"name": expected_file, "id": 0, "scale": scale}


def handshake(client, decoder):
    props = client.query("/props")
    models = client.query("/v1/models")["data"]
    adapters = client.query("/lora-adapters")
    if (
        client.query("/health").get("status") != "ok"
        or props.get("total_slots") != 1
        or props.get("build_info") != decoder["build"]
        or props["default_generation_settings"]["n_ctx"] != decoder["n_ctx"]
        or Path(props["model_path"]).name != decoder["gguf"]
        or Path(models[0]["id"]).name != decoder["gguf"]
        or decoder["slot"] != 0
        or decoder["total_slots"] != 1
        or not adapters
    ):
        raise ValueError("Unexpected decoder runtime")
    expected = decoder["adapter"]
    identity = adapter_identity(adapters, decoder["lora"], Path(expected["file"]).name)
    if identity["scale"] != expected["scale"] or adapters[0]["scale"] != expected["scale"]:
        raise ValueError("Changed adapter scale")
    return {
        "build": decoder["build"],
        "model": decoder["gguf"],
        "adapter": identity,
        "port": client.port,
        "markers": panel.digest(panel.packed(client.markers())),
    }


def complete(server, message, config, markers, lora, probabilities=True):
    body = signal.body(message, markers, config, lora, probabilities=probabilities)
    try:
        with closing(server.events(body)) as stream:
            return signal.parse(stream, markers, body["n_probs"], body["n_predict"])
    except (http.client.HTTPException, json.JSONDecodeError, UnicodeError):
        raise RuntimeError("Invalid completion transport") from None


def probe(instructions, run):
    checks = []
    examples = (
        "In this example, Nara has three blue pencils. What color are her pencils?",
        "The sample label has the number thirty-seven. What number is on it?",
    )
    for arm, demo in zip(signal.ARMS, examples, strict=True):
        message = signal.prompt(instructions[arm], demo)
        plain = run(message, False)
        measured = run(message, True)
        if any(plain[k] != measured[k] for k in ("answer", "output_tokens", "prompt_tokens")):
            raise signal.InvalidSignal("changed_greedy_response")
        checks.append({
            "arm": arm, "same": True, "answer_hash": panel.digest(measured["answer"]),
            "tokens": measured["output_tokens"], "prompt_tokens": measured["prompt_tokens"],
            "content_tokens": measured["content_tokens"],
        })
    return checks


def connect(journal, design, port, deadline):
    config = design["decoder"]
    old = panel.read(Path(design["inputs"]["anchor_source"]))["decoder"]
    warmup = not ledger.SERVER.exists()
    start = time.time()
    client = LocalServer(port, deadline)
    if warmup:
        if journal.split != "dev" or journal.rows:
            raise ValueError("Missing decoder identity")
        client.deadline = min(deadline, start + config["estimated_wall_s"]["decoder_warmup_included"])
    signature = handshake(client, old)
    markers = client.markers()
    if signature["markers"] != panel.digest(panel.packed(markers)):
        raise signal.InvalidSignal("changed_tokenizer")

    def generate(message, probabilities=True):
        return complete(client, message, config, markers, old["lora"], probabilities)

    if warmup:
        journal.reserve_probes()
        parity = probe(ledger.systems(), generate)
        client.timeout()
        panel.freeze(ledger.SERVER, {
            "started": start, "identity": signature, "checks": parity, "warmup_s": time.time() - start
        })
        client.deadline = deadline
    elif panel.read(ledger.SERVER)["identity"] != signature:
        raise ValueError("Decoder configuration changed")

    def ready():
        if client.query("/health").get("status") != "ok":
            raise recovery.Paused("Decoder unavailable before reservation")
        client.timeout()

    return ready, generate


def run(split, port, slot_end, *, resume=False):
    with recovery.exclusive():
        design = panel.read(panel.DESIGN)
        budget = design["decoder"]["estimated_wall_s"]["decoder_hard_max"]
        if split == "test":
            from scripts.policy_confidence_audit import verify_dev
            from scripts.policy_confidence_score import calibration

            verify_dev()
            calibration()
            budget -= panel.read(ledger.RECEIPTS["dev"])["active_s"]
        elif ledger.SERVER.exists() and not resume:
            raise ValueError("Existing decoder slot")
        requests = ledger.jobs(split)
        with recovery.checkpoint(split, requests, resume=resume) as journal:
            issued = recovery.status(journal.db)["rows_reserved"]
            if ledger.SERVER.exists():
                journal.pin("implementation", ledger.files(split), required=bool(issued))
            elif issued or split != "dev":
                raise ValueError("Missing decoder identity")
            journal.recover()
            if len(journal.rows) < len(requests):
                with journal.lease(slot_end, budget) as deadline:
                    ready, generate = connect(journal, design, port, deadline)
                    journal.pin("implementation", ledger.files(split))
                    journal.dispatch(ready, generate)
            receipt = journal.finish()
        records = ledger.predictions(split)
        print(split, receipt["n"], "ok", sum(r["status"] == "ok" for r in records.values()),
              "active_s", receipt["active_s"], receipt["progress"])


def cutoff(value):
    end = datetime.fromisoformat(value)
    if end.tzinfo is None:
        raise ValueError("Decoder slot end must include timezone")
    return end.timestamp()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=panel.SPLITS)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--released", action="store_true", required=True)
    parser.add_argument("--slot-end", type=cutoff, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.split, args.port, args.slot_end, resume=args.resume)

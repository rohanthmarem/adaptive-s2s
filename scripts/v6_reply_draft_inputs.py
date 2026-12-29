from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
import signal
import struct
import sys
import unittest
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

from inkling_duplex import reply_projection as lookup
from scripts import v6_reply_projection as screen

PLAN = ROOT / "experiments/decode/reply_projection/input_plan.json"
V11 = ROOT / "experiments/synthesis/first_audio_v11/capture/registration.json"
OUTPUT = ROOT / "out/decode/reply_projection"
GPU = "D22 validation greedy trace"
PREVIOUS = {"capture": "synthetic", "screen": "capture"}
PANEL = 460
WIDTH = 1024
MAX_PROMPT = 99


class Drift(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Drift(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fixed(path, expected, limit=screen.MAX_BYTES):
    require(path.resolve(strict=True) == path and path.is_file(), "file_type")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit and sha(raw) == expected, "file_identity_" + path.name)
    return raw


def read(raw):
    return json.loads(raw, object_pairs_hook=screen.unique, parse_constant=screen.reject_number)


def roster(order):
    return sha(b"".join(map(screen.digest, order)))


def select(rows, expected):
    require(len(rows) == PANEL and all(r["split"] == "validation" for r in rows), "split")
    keys = [(r["utterance_id"], r["audio_sha256"]) for r in rows]
    audio = [key[1] for key in keys]
    require(keys == sorted(keys) and len(set(audio)) == PANEL and roster(audio) == expected, "order")
    return audio[:screen.RECORDINGS]


def ids_hash(ids, limit):
    require(type(ids) is list and 0 < len(ids) <= limit, "id_length")
    require(all(type(i) is int and 0 <= i < lookup.VOCAB for i in ids), "id_range")
    return sha(struct.pack(f"<{len(ids)}q", *ids))


def first_slot(ids):
    require(lookup.PAD not in ids and ids.count(lookup.START) == ids.count(lookup.END) == 1
            and ids.count(lookup.SLOT) == 8, "markers")
    start = ids.index(lookup.START)
    require(tuple(ids[start:start + 10]) == lookup.BAND, "slot_positions")
    return start + 1


def unpad(padded):
    require(len(padded) == MAX_PROMPT and all(type(i) is int for i in padded), "archive_width")
    end = padded.index(lookup.PAD) if lookup.PAD in padded else MAX_PROMPT
    require(all(x == lookup.PAD for x in padded[end:]), "internal_padding")
    ids = padded[:end]
    ids_hash(ids, MAX_PROMPT)
    first_slot(ids)
    return ids


def proof(row):
    require(type(row) is dict and set(row) == screen.FIELDS, "trace_fields")
    screen.digest(row["audio_sha256"])
    screen.digest(row["slots_sha256"])
    ids, answer = row["prompt_ids"], row["tokens"]
    prompt_sha = ids_hash(ids, MAX_PROMPT)
    answer_sha = ids_hash(answer, lookup.LIMIT)
    capped = answer[-1] not in lookup.STOPS
    require(not set(answer[:-1]).intersection(lookup.STOPS) and row["limited"] is capped
            and (not capped or len(answer) == lookup.LIMIT), "stop")
    return dict(audio_sha256=row["audio_sha256"], prompt_sha256=prompt_sha, prompt_length=len(ids),
                slot_start=first_slot(ids), slots_sha256=row["slots_sha256"],
                answer_sha256=answer_sha, generated_count=len(answer), limited=capped)


def verify(row, observed, audio):
    expected = proof(row)
    require(row["audio_sha256"] == audio and observed == expected
            and all(type(observed[k]) is type(v) for k, v in expected.items()), "row_drift")


def collect(order, capture):
    require(len(order) == len(set(order)) == screen.RECORDINGS, "roster_size")
    rows, evidence, repeated = [], [], {}
    for index, audio in enumerate(order):
        row, observed = capture(index, audio)
        verify(row, observed, audio)
        key = observed["prompt_sha256"], observed["slots_sha256"]
        answer = observed["answer_sha256"]
        require(repeated.setdefault(key, answer) == answer, "repeated_greedy")
        rows.append(row)
        evidence.append(observed)
    return rows, evidence


def audit(raw, source_raw, plan_sha, roster_sha):
    source, trace = read(source_raw), read(raw)
    require(type(source) is dict and set(source) == {"plan_sha256", "roster_sha256", "recordings", "rows"}
            and type(source["recordings"]) is int and source["recordings"] == screen.RECORDINGS
            and type(source["rows"]) is list and type(trace) is dict and type(trace.get("rows")) is list,
            "source_fields")
    require(trace == screen.HEADER | {"source_sha256": sha(source_raw), "rows": trace["rows"]}
            and type(trace["max_new_tokens"]) is int
            and all(type(x) is int for x in trace["stops"]), "header")
    require(source["plan_sha256"] == plan_sha and source["roster_sha256"] == roster_sha, "origin")
    order = [r["audio_sha256"] for r in source["rows"]]
    require(len(trace["rows"]) == len(source["rows"]) == len(set(order)) == screen.RECORDINGS
            and roster(order) == roster_sha, "trace_order")
    for row, observed, audio in zip(trace["rows"], source["rows"], order, strict=True):
        verify(row, observed, audio)


def inputs(source):
    import numpy as np
    from scripts import v6_delivery_data as data
    from scripts import v6_delivery_pool as pool
    from scripts import v6_delivery_probe as probe
    from scripts import v6_delivery_turn as turn
    from scripts.synthesis_first_audio_v11 import capture_data as v11

    config = source["decoder"]
    arm = config["arm"]
    runs = read(data.receipt("pool_dev").read_bytes())["runs"]
    require(arm == "continued.all.32677.pooled" and runs[arm]["sha256"] == config["classifier_sha256"]
            and runs[arm]["features"]["validation"] == config["features_sha256"]
            and runs[arm]["dimension"] == source["features"]["dim"] == 768, "readout")
    classifier = pool.classifier(arm, runs)
    path = pool.path(arm.removesuffix(".pooled"), "validation")
    v11.verify(path, config["features_sha256"])
    with np.load(path, allow_pickle=False) as arrays:
        require(arrays.files == ["hidden"], "feature_keys")
        hidden = arrays["hidden"]
    path = data.ROOT / "language/validation.npz"
    v11.verify(path, config["prompt_archive_sha256"])
    with np.load(path, allow_pickle=False) as arrays:
        prompts = arrays["audio"]
    require(hidden.shape == (PANEL, 768) and hidden.dtype == np.float32
            and prompts.shape == (PANEL, MAX_PROMPT) and prompts.dtype == np.int32, "archive_shape")
    result = []
    for index in range(screen.RECORDINGS):
        posterior = probe.probabilities(classifier, hidden[index:index + 1])[0]
        code = int(turn.weights_for(None, "hard", lambda _: posterior).argmax())
        result.append((unpad(prompts[index].tolist()), code))
    return result


@dataclass
class Witness:
    ids: list[int]
    audio: str
    prefix: dict | None = None
    output: dict | None = None

    def observe_prefix(self, prompt, start, actual, reference):
        require(self.prefix is None and start == first_slot(self.ids)
                and sha(prompt) == ids_hash(self.ids, MAX_PROMPT), "prefix_drift")
        require(len(actual) == 8 * WIDTH * 2 and actual == reference, "slot_drift")
        self.prefix = dict(prompt_sha256=sha(prompt), prompt_length=len(prompt) // 8,
                           slot_start=start, slots_sha256=sha(actual))

    def observe_output(self, raw, result):
        require(self.prefix is not None and self.output is None, "decode_order")
        self.output = dict(answer_sha256=sha(raw), generated_count=result["generated_count"],
                           limited=result["limited"])

    def finish(self, payload):
        require(payload["status"] == "generated" and self.prefix and self.output, "missing_capture")
        require(payload["result"]["generated_count"] == len(payload["tokens"]), "return_length")
        row = dict(audio_sha256=self.audio, prompt_ids=self.ids, tokens=payload["tokens"],
                   limited=payload["result"]["limited"], slots_sha256=self.prefix["slots_sha256"])
        observed = dict(audio_sha256=self.audio) | self.prefix | self.output
        verify(row, observed, self.audio)
        return row, observed


def capture_one(model, table, vocab, source, audio, text, ids, code):
    import torch
    from inkling_duplex import apple_generation as apple
    from inkling_duplex.spoken_history import projected_spans
    from scripts import v6_dialogue_call as dialogue
    from scripts.synthesis_first_audio_v11 import capture, capture_data

    witness = Witness(ids, audio)
    request = capture_data.Request(tuple(ids), text, code)
    span, decode = apple.audio_span, dialogue.call.reply.decode

    def observe(prompt, width, bridge, slots, zero):
        require(bridge is table and width == WIDTH and zero is False and prompt.dtype == torch.int64
                and slots.dtype == torch.float32 and slots.shape == (1, 5), "prefix_type")
        actual = span(prompt, width, bridge, slots, zero)
        start, values = actual
        prior = torch.eye(5, dtype=torch.float32)[[code]]
        ((position, expected),) = projected_spans(torch.tensor([ids]), WIDTH, table, prior)
        require(position == start and values.shape == (1, 8, WIDTH) and values.dtype.str == "<f2",
                "slot_layout")
        witness.observe_prefix(prompt.numpy().tobytes(), start, values.tobytes(), expected.tobytes())
        return actual

    def final(tokenizer, tokens, stops):
        require(tokenizer is vocab and list(stops) == screen.HEADER["stops"], "decoder")
        result = decode(tokenizer, tokens, stops)
        witness.observe_output(torch.tensor(tokens, dtype=torch.int64).numpy().tobytes(), result)
        return result

    with patch.object(apple, "audio_span", observe), patch.object(dialogue.call.reply, "decode", final):
        payload, _ = capture.capture_one(model, table, request, vocab, source)
    return witness.finish(payload)


def verify_trace(folder, seal, plan_sha):
    trace = fixed(folder / "trace.json", seal["trace_sha256"])
    source = fixed(folder / "source.json", seal["source_sha256"])
    schedule = read(fixed(folder / "selection.json", seal["selection_sha256"]))
    require(schedule == {"plan_sha256": plan_sha, "roster_sha256": seal["roster_sha256"],
                         "recordings": screen.RECORDINGS}, "selection")
    ledger = fixed(folder / "requests.jsonl", seal["requests_sha256"])
    expected = [{"index": i, "stage": stage} for i in range(screen.RECORDINGS)
                for stage in ("reserved", "generated")]
    require(ledger.endswith(b"\n") and list(map(read, ledger.splitlines())) == expected, "request_ledger")
    audit(trace, source, plan_sha, seal["roster_sha256"])
    return trace


def extract(folder, plan_sha, end):
    from scripts.synthesis_first_audio_v11 import capture_data as v11
    from scripts.synthesis_first_audio_v11 import capture_io as io

    registration = io.registration()
    source = registration["input"]
    sys.path[:0] = [str(ROOT / p) for p in registration["python_path"]]
    require({k: version(k) for k in source["runtime"]} == source["runtime"], "runtime")
    require(source["turns"] == PANEL and source["prompts"]["max_prompt"] == MAX_PROMPT
            and source["stops"] == screen.HEADER["stops"]
            and source["decoder"]["max_new_tokens"] == lookup.LIMIT, "configuration")
    require("scripts.v6_map_audio" not in sys.modules and "scripts.maptask_download" not in sys.modules,
            "unexpected_frontend")
    sys.modules["scripts.v6_map_audio"] = ModuleType("scripts.v6_map_audio")
    import pyarrow as pa
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    metadata = v11.metadata(source)
    order = select(metadata, source["order"])
    selection = dict(plan_sha256=plan_sha, roster_sha256=roster(order), recordings=screen.RECORDINGS)
    selection_sha = io.write_once(folder / "selection.json", selection)
    prompts = inputs(source)
    table = v11.requested_bridge(source)
    vocab, snapshot = v11.language(source)
    import mlx.core as mx
    from inkling_duplex.spoken_history import DialogueDecoder

    require(mx.metal.is_available() and mx.default_device().type == mx.gpu, "metal")
    model = DialogueDecoder.load(snapshot, [w for w in source["weights"] if w.endswith(".safetensors")])
    require(model.width == WIDTH and model.vocab == lookup.VOCAB, "model_shape")
    for path in registration["pins"]:
        if "/mlx_lm/models/" in path:
            module = sys.modules.get("mlx_lm.models." + Path(path).stem)
            if module is not None:
                require(Path(module.__file__).resolve() == (ROOT / path).resolve(), "model_origin")
    with (folder / "requests.jsonl").open("xb") as journal:
        def generate(index, audio):
            require((end - datetime.now(UTC)).total_seconds() > 6, "reserve_deadline")
            io.log(journal, {"index": index, "stage": "reserved"})
            row = capture_one(model, table, vocab, source, audio, metadata[index]["text"], *prompts[index])
            io.log(journal, {"index": index, "stage": "generated"})
            return row

        rows, evidence = collect(order, generate)
    mx.synchronize()
    require("scripts.maptask_download" not in sys.modules and io.registration() == registration,
            "registration_changed")
    source_sha = io.write_once(folder / "source.json", selection | {"rows": evidence})
    trace_sha = io.write_once(folder / "trace.json", screen.HEADER | {"source_sha256": source_sha, "rows": rows})
    seal = dict(selection_sha256=selection_sha, source_sha256=source_sha, trace_sha256=trace_sha,
                requests_sha256=io.digest(folder / "requests.jsonl"),
                roster_sha256=selection["roster_sha256"], recordings=len(rows), mlx_peak_bytes=int(mx.get_peak_memory()))
    verify_trace(folder, seal, plan_sha)
    return seal


def synthetic(suites):
    suite = unittest.TestSuite()
    for name, size in suites.items():
        group = unittest.defaultTestLoader.loadTestsFromName(name)
        require(group.countTestCases() == size, "suite_count")
        suite.addTests(group)
    result = unittest.TextTestRunner(failfast=True, verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped and not result.expectedFailures
            and result.testsRun == sum(suites.values()), "synthetic_failure")
    return {"passed": result.testsRun}


def worker(ticket, plan, previous, folder):
    from scripts.synthesis_first_audio_v11 import capture_io as io

    stage, parent = ticket["stage"], os.getppid()
    grant = read(fixed(folder / "launch.json", os.environ["D22_LAUNCH"]))
    require(grant == ticket | {"parent": parent} and os.getpid() == os.getpgrp()
            and not (folder / "result.json").exists()
            and all(os.environ.get(k) == "1" for k in io.primary.protected.THREAD_LIMITS)
            and os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "worker_authority")
    io.write_once(folder / "started.json", {"worker": os.getpid()})
    if stage == "capture":
        lock = Path.home() / ".cache/adaptive-s2s/local-llm-gpu.lock"
        require(lock.read_text().strip() == f"{GPU} (launcher PID {parent})", "gpu_lease")
        product = extract(folder, ticket["plan_sha256"], datetime.fromisoformat(ticket["end"]))
    elif stage == "synthetic":
        product = synthetic(plan["suites"])
    else:
        seal = previous["product"]
        raw = verify_trace(OUTPUT / "capture", seal, ticket["plan_sha256"])
        product = screen.evaluate(raw, seal["trace_sha256"], seal["roster_sha256"])
    if stage != "capture":
        require(not {"torch", "numpy", "mlx", "mlx_lm", "transformers", "pyarrow"}.intersection(sys.modules),
                "real_import")
    io.write_once(folder / "product.json", product)


def check_host():
    from scripts.decode_d18_shadow_admission import processes, worker as workload

    require(not any(workload(cmd, state[0]) for _, _, state, _, _, cmd in processes().values()),
            "other_workload")


def supervise(ticket, plan, folder):
    from scripts.synthesis_first_audio_v11 import capture_guard as control
    from scripts.synthesis_first_audio_v11 import capture_io as io

    stage = ticket["stage"]
    real = stage == "capture"
    cap = plan["stages"][stage]["cap_mib"]
    begin, end = map(datetime.fromisoformat, (ticket["start"], ticket["end"]))
    guard = None
    result = ticket | {"passed": False, "status_guard": {}}
    folder.mkdir(parents=True, mode=0o700)
    io.write_once(folder / "attempt.json", ticket)
    try:
        with patch.object(control.protected, "bounds", return_value=(begin, end, cap)):
            guard = (control.CaptureReservation if real else control.protected.Reservation)("measure")
        guard.check(launch=True)
        check_host()
        if real:
            status = control.Status(guard, result["status_guard"])
            status.spec["free_inactive_gib"] = [12]
            status.status()
            guard.env.update(SYNTHESIS_V11_CAPTURE=plan["pins"][str(V11.relative_to(ROOT))],
                             SYNTHESIS_V11_REGISTRATION=read(V11.read_bytes())["text_registration"],
                             HF_HUB_DISABLE_PROGRESS_BARS="1", ARROW_NUM_THREADS="1", POLARS_MAX_THREADS="1")
        guard.preflight()
        check_host()
        with control.acquire_gpu(GPU) if real else nullcontext():
            guard.check(launch=True)
            guard.env["D22_LAUNCH"] = io.write_once(folder / "launch.json", ticket | {"parent": os.getpid()})
            command = [sys.executable, "-I", "-B", "-u", *([] if real else ["-S"]), *sys.argv]
            guard.command("d22_" + stage, command)
        guard.check()
        verify_plan(ticket["plan_sha256"])
        product = read((folder / "product.json").read_bytes())
        if real:
            verify_trace(folder, product, ticket["plan_sha256"])
        if stage == "synthetic":
            require(product == {"passed": sum(plan["suites"].values())}, "synthetic_count")
        guard.check()
        result.update(product=product, passed=True)
    except BaseException as error:
        result["failure"] = str(error) if isinstance(error, (Drift, SystemExit)) else type(error).__name__
        raise
    finally:
        if guard is not None:
            result["guard"] = guard.receipt()
        result["released"] = datetime.now(UTC).isoformat()
        digest = io.write_once(folder / "result.json", result)
        print(json.dumps({"stage": stage, "passed": result["passed"], "result_sha256": digest,
                          "released": result["released"]}), flush=True)


def verify_plan(expected):
    plan = read(fixed(PLAN, expected))
    for name, pin in plan["pins"].items():
        contents = fixed(ROOT / name, pin)
        if name in plan["inherit"]:
            for source, digest in read(contents)[plan["inherit"][name]].items():
                if source.startswith(("scripts/", "src/", "tests/")):
                    fixed(ROOT / source, digest)
    return plan


def prior(stage, prior_sha, plan_sha, start):
    if stage not in PREVIOUS:
        require(prior_sha is None, "unexpected_prior")
        return None
    name = PREVIOUS[stage]
    report = read(fixed(OUTPUT / name / "result.json", prior_sha))
    require(report["passed"] is True and report["stage"] == name and report["plan_sha256"] == plan_sha
            and datetime.fromisoformat(report["released"]) <= start, "previous_stage")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("synthetic", "capture", "screen"))
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--prior-sha256")
    parser.add_argument("--start-utc", required=True, type=datetime.fromisoformat)
    options = parser.parse_args()
    stage, start = options.stage, options.start_utc
    child = "D22_LAUNCH" in os.environ
    require(sys.flags.isolated and sys.dont_write_bytecode and sys.platform == "darwin"
            and sys.flags.no_site == (not child or stage != "capture")
            and Path.cwd() == ROOT and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    plan = verify_plan(options.plan_sha256)
    end = start + timedelta(seconds=plan["stages"][stage]["seconds"])
    require(start.tzinfo == UTC and start <= datetime.now(UTC) < end, "outside_window")
    folder = OUTPUT / stage
    require(folder.resolve() == folder, "output_path")
    previous = prior(stage, options.prior_sha256, options.plan_sha256, start)
    ticket = dict(stage=stage, plan_sha256=options.plan_sha256, prior_sha256=options.prior_sha256,
                  start=start.isoformat(), end=end.isoformat())
    if child:
        worker(ticket, plan, previous, folder)
    else:
        from scripts.synthesis_first_audio_v11.guard import stop

        signal.signal(signal.SIGTERM, stop)
        with (ROOT / "experiments/decode/live_asr/implementation.json").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            supervise(ticket, plan, folder)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        frame = error.__traceback__
        while frame.tb_next:
            frame = frame.tb_next
        print(str(error) if isinstance(error, Drift) else type(error).__name__,
              Path(frame.tb_frame.f_code.co_filename).name, frame.tb_lineno, file=sys.stderr)
        raise SystemExit(1) from None

import argparse
import base64
import math
import os
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from scripts import reasoning_binding_wire as wire
    from scripts import reasoning_links_wire as links
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reasoning_binding_wire as wire
    import reasoning_links_wire as links

check = wire.check
SOURCE = ("reasoning_links_wire.py", "reasoning_links_model.py", "reasoning_links_train.py",
          "reasoning_binding_wire.py", "reasoning_binding_model.py")


def percentile(values, fraction):
    check(values and 0 < fraction <= 1, "percentile")
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def timings(values):
    return {"n": len(values), "median": percentile(values, .5), "p95": percentile(values, .95), "max": max(values)}


def seal(payload, cert):
    clear = wire.raw(payload)
    data = subprocess.run(
        ["openssl", "smime", "-encrypt", "-binary", "-outform", "DER", "-aes-256-cbc", str(cert)],
        check=True, input=clear, capture_output=True, timeout=8,
    ).stdout
    return {"plaintext_sha256": wire.sha(clear), "ciphertext_sha256": wire.sha(data),
            "ciphertext": base64.b64encode(data).decode()}


def save_progress(summary):
    tmp = Path("return.pending")
    tmp.write_bytes(wire.raw(summary))
    tmp.replace("return.json")


def configure():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DOWNLOAD_TIMEOUT="60",
                      TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def load_model(plan):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    check(transformers.__version__ == plan["transformers"], "version")
    names = plan["tokenizer"] | plan["weights"]
    folder = Path(snapshot_download(plan["model"], revision=plan["revision"], token=False, max_workers=2,
                                    allow_patterns=list(names)))
    check(folder.name == plan["revision"], "revision")
    for name, digest in names.items():
        with (folder / name).open("rb") as stream:
            check(wire.hashlib.file_digest(stream, "sha256").hexdigest() == digest, "snapshot")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    lm, info = Qwen3_5ForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", output_loading_info=True,
    )
    check(not info["missing_keys"] and not info["mismatched_keys"], "model_loading")
    lm.eval().requires_grad_(False).cuda()
    check(lm.get_input_embeddings().weight.shape[1] == plan["features"]["width"], "embedding_width")
    return lm, tok


def packet_valid(packet):
    check(set(packet) == {"job", "lock", "plan", "template", "recipients", "splits",
                          "supervision", "wire", "target", "weights", "annotations"}, "packet_fields")
    target = packet["target"]
    check(target in ("dev", "held") and wire.identity(packet["job"]) and
          set(packet["recipients"]) == {target} and wire.DIGEST.fullmatch(packet["recipients"][target]),
          "target")
    required = {"train", "calibration"} if target == "dev" else set()
    check(set(packet["splits"]) == required | {target} and set(packet["supervision"]) == required, "labels")
    if target == "dev":
        check(packet["weights"] is None, "warm_start")
        audit = links.check_annotations(packet["splits"]["train"], packet["annotations"])
        check(all(packet["wire"]["structure"][k] == v for k, v in audit.items()), "annotation_binding")
    else:
        check(packet["annotations"] is None and "structure" not in packet["wire"], "held_annotations")
        check(type(packet["weights"]) is dict and set(packet["weights"]) == {"temperatures", "state"},
              "held_state")
    _, counts = wire.public_audit(packet["splits"], packet["plan"])
    check(counts == packet["wire"]["public"] and set(packet["wire"]["tokens"]) == set(counts), "public_pin")
    for split in sorted(required):
        wire.key_index(packet["splits"][split], packet["supervision"][split], split, packet["plan"])


def schedule_and_targets(model, public, private, pairs, split, plan, device):
    labels, _ = wire.key_index(public, private, split, plan)
    order = model.base.schedule(public, labels, pairs, plan["training"], device) if split == "train" else None
    return order, model.base.targets(labels, pairs, device)


def solve(model, lm, packet, packets, targets, guard, progress, checkpoint):
    plan = packet["plan"]
    target = packet["target"]
    device = next(lm.parameters()).device
    data = packet["splits"]
    metrics = {"prefill": {}}

    def extract(split):
        features, report = model.extract(lm, packets[split][0], plan, guard,
                                         lambda *values: progress(split, *values))
        metrics["prefill"][split] = report
        return features

    if target == "dev":
        def training_inputs(split):
            return schedule_and_targets(model, data[split], packet["supervision"][split],
                                        packets[split][1], split, plan, device)

        features = extract("train")
        order, train = training_inputs("train")
        annotations = model.structural_targets(targets, features)
        heads, metrics["fit"] = model.fit(features, train, order, annotations, plan, guard,
                                          lambda *values: progress("fit", *values))
        del features, train, order, annotations
        _, calibration = training_inputs("calibration")
        temperatures, metrics["calibration"] = model.calibrate(heads, extract("calibration"), calibration, plan)
        state = model.pack(heads, temperatures)
        checkpoint(state, metrics)
    else:
        check(targets is None, "inference_annotations")
        state = packet["weights"]
    restored, temperatures = model.restore(state, plan, device)
    metrics["state"] = wire.pin(state)
    features = extract(target)
    guard()
    start = time.monotonic()
    result = model.predict(restored, features, temperatures, plan["arms"], plan["calibration"])
    metrics["prediction_seconds"] = time.monotonic() - start
    if target == "dev":
        repeat = model.predict(heads, features, temperatures, plan["arms"], plan["calibration"])
        check(repeat == result, "replay_predictions")
    records = model.base.join(result, packets[target][1])
    wire.prediction_index(data[target], records, plan["arms"])
    timing = model.cost(restored, temperatures, plan, device, guard)
    metrics["probe"] = {k: timings(v) for k, v in timing["milliseconds"].items()}
    times = timing["milliseconds"]
    metrics["delta_ms"] = {k: timings([x - y for x, y in zip(times["links"], times[k], strict=True)])
                           for k in ("binding", "unlinked")}
    metrics["probe_raw"] = timing
    return records, metrics


def run(packet, deadline, summary):
    import torch
    import reasoning_links_model as model

    plan, target = packet["plan"], packet["target"]
    resource = plan["runtime"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(plan["training"]["seed"])
    device = torch.cuda.get_device_name()
    free, capacity = torch.cuda.mem_get_info()
    check("T4" in device and free >= resource["minimum_free_gib"] * (2 ** 30), "device")
    limit = resource["max_reserved_gib"] * (2 ** 30)
    torch.cuda.set_per_process_memory_fraction(limit / capacity)
    summary.update(device=device, initial_free=free, torch=str(torch.__version__), stage="load_model")

    def guard():
        summary["peak_bytes"] = torch.cuda.max_memory_reserved()
        check(summary["peak_bytes"] <= limit, "memory")
        check(time.time() < deadline - resource["deadline_margin"], "deadline")

    guard()
    lm, tok = load_model(plan)
    report, packets, targets = links.encode(tok, packet["template"], packet["splits"], packet["annotations"], plan)
    check(report == packet["wire"], "token_ownership")
    summary.update(wire_pin=wire.pin(report), revision=plan["revision"], transformers=plan["transformers"],
                   stage="verified", steps={}, projections={})
    cert = Path(target + ".pem")
    save_progress(summary)

    def progress(stage, step, total, elapsed):
        guard()
        summary["stage"] = stage
        summary["steps"][stage] = step
        if step not in (1, 4, 12, total) and step % 24:
            return
        rate = elapsed / step
        remaining = total - step
        if stage == "train":
            remaining += sum(report["tokens"][s]["batches"] for s in ("calibration", "dev"))
        forecast = 2.0 * rate * remaining + {"train": 150, "fit": 40, "calibration": 15}.get(stage, 5)
        summary["projections"][stage] = dict(observed=elapsed, remaining=forecast, total=total)
        if step >= min(total, 12):
            check(time.time() + forecast < deadline - resource["deadline_margin"], "forecast")
        save_progress(summary)

    def encrypted(key, value):
        guard()
        check(wire.sha(cert.read_bytes()) == packet["recipients"][target], "certificate")
        identity = {k: packet[k] for k in ("job", "lock", "target")}
        summary["sealed"][key] = seal(identity | value, cert)
        save_progress(summary)

    def checkpoint(state, metrics):
        summary["state"] = wire.pin(state)
        encrypted("checkpoint", {"weights": state, "metrics": metrics})

    records, metrics = solve(model, lm, packet, packets, targets, guard, progress, checkpoint)
    guard()
    check(metrics["state"] == (summary["state"] if target == "dev" else wire.pin(packet["weights"])), "state_pin")
    summary.update(stage="seal", count=len(records), state=metrics["state"])
    encrypted(target, {"metrics": metrics, "rows": records})
    guard()
    summary.update(stage="sealed", ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    parser.add_argument("deadline", type=int)
    args = parser.parse_args()
    configure()
    check(not Path("return.json").exists(), "reused_job")
    summary = dict(packet=args.digest, ok=False, started=time.time(), stage="setup", sealed={})
    try:
        check(time.time() < args.deadline <= time.time() + 900, "window")
        data = Path("public.json").read_bytes()
        check(wire.sha(data) == args.digest, "packet")
        packet = wire.parse(data)
        packet_valid(packet)
        target = packet["target"]
        sources = {k: wire.sha(Path(k).read_bytes()) for k in SOURCE}
        summary.update(job=packet["job"], lock=packet["lock"], recipients=packet["recipients"], target=target,
                       source_sha256=sources)
        check(wire.sha(Path(target + ".pem").read_bytes()) == packet["recipients"][target], "recipient")
        save_progress(summary)
        run(packet, args.deadline, summary)
        check(sources == {k: wire.sha(Path(k).read_bytes()) for k in SOURCE} and
              wire.sha(Path("public.json").read_bytes()) == args.digest, "artifact_drift")
    except Exception as exc:
        summary.update(ok=False, error=type(exc).__name__, locations=[])
        frame = exc.__traceback__
        while frame is not None:
            name = Path(frame.tb_frame.f_code.co_filename).name
            if name.startswith(("reasoning_links_", "reasoning_binding_")):
                summary["locations"].append([name, frame.tb_lineno])
            frame = frame.tb_next
        if isinstance(exc, wire.Rejected):
            summary["reason"] = str(exc)[:48]
    finally:
        summary["finished"] = time.time()
        save_progress(summary)
    if not summary["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

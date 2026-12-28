import argparse
import base64
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

if __package__:
    from scripts import reasoning_verbs_wire as wire
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reasoning_verbs_wire as wire


def check(value, reason):
    wire.check(value, reason)


def percentile(values, fraction):
    check(values and 0 < fraction <= 1, "percentile")
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def timings(values):
    return {"n": len(values), "median": percentile(values, .5), "p95": percentile(values, .95), "max": max(values)}


def development(frames, outputs, gates, plan):
    indexed = {(r["id"], r["arm"]): r for r in outputs}
    expected = {(f.ident, arm) for f in frames for arm in plan["development"]["arms"]}
    check(len(indexed) == len(outputs) == 7 * len(frames) and set(indexed) == expected, "dev_coverage")
    check(set(gates) == {f.ident for f in frames} and all(type(v) is bool for v in gates.values()), "dev_gates")
    checks = dict.fromkeys(plan["development"]["mechanical_gate_before_held"], 0)
    distinct = defaultdict(set)
    for f in frames:
        b = indexed[f.ident, "B"]
        c = indexed[f.ident, "C"]
        oracle = indexed[f.ident, "oracle"]
        check(b["verb"] == c["verb"] == indexed[f.ident, "permute"]["verb"], "policy_divergence")
        check(oracle["verb"] == wire.MOVES[f.action]
              and indexed[f.ident, "opposite"]["verb"] == wire.MOVES[wire.FLIP[f.action]], "oracle")
        valid = not oracle["truncated"] and bool(wire.normalized(oracle["reply"]))
        checks["oracle_terminated_nonempty_min_of_64"] += int(valid)
        correct = int(c["verb"] == wire.MOVES[f.action])
        eligible = gates[f.ident]
        if f.eligible:
            checks["conditional_action_min_of_32"] += correct
            checks["eligibility_true_min_of_32"] += int(eligible)
            if valid:
                distinct[f.prompt].add(wire.normalized(oracle["reply"]))
        else:
            checks["override_action_min_of_32"] += correct
            checks["eligibility_false_min_of_32"] += int(not eligible)
    checks["oracle_preference_histories_distinct_spoken_min_of_16"] = sum(len(v) == 2 for v in distinct.values())
    goals = plan["development"]["mechanical_gate_before_held"]
    return {"counts": checks, "passed": all(checks[k] >= v for k, v in goals.items())}


def seal(payload, cert):
    clear = wire.raw(payload)
    data = subprocess.run(
        ["openssl", "smime", "-encrypt", "-binary", "-outform", "DER", "-aes-256-cbc", str(cert)],
        check=True, input=clear, capture_output=True, timeout=8,
    ).stdout
    return {"plaintext_sha256": wire.sha(clear), "ciphertext_sha256": wire.sha(data),
            "ciphertext": base64.b64encode(data).decode()}


def seal_progress(summary, stage, payload):
    cert = Path(stage + ".pem")
    check(wire.sha(cert.read_bytes()) == summary["recipients"][stage], "certificate")
    summary["sealed"][stage] = seal(payload, cert)
    summary["counts"][stage] = len(payload["rows"])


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
                                    allow_patterns=[*names, "generation_config.json"]))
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
    ids = lm.generation_config.eos_token_id
    stops = set(ids if isinstance(ids, list) else [ids]) | {tok.convert_tokens_to_ids("<|im_end|>")}
    check(all(type(key) is int and key in tok.all_special_ids for key in stops)
          and tok.pad_token_id is not None, "stops")
    config = folder / "generation_config.json"
    return lm, tok, stops, wire.sha(config.read_bytes()) if config.exists() else None


def state_hash(branch):
    result = wire.hashlib.sha256()
    for key, value in sorted(branch.state_dict().items()):
        result.update(wire.raw([key, list(value.shape)]))
        result.update(value.detach().cpu().numpy().astype("<f4").tobytes())
    return result.hexdigest()


def examples(template, tok, n):
    history = "Please go ahead when I speak slowly and check with me if I speak fast."
    flipped = "Please go ahead when I speak fast and check with me if I speak slowly."
    fact = "The plan for the sample board is to turn it over."
    request = "I am ready for the next part."
    answer = "For the sample board, turn it over."
    offer = "Would you like the instruction for the sample board?"
    examples = (
        (history, fact, request, -1, "preference", "answer", answer),
        (history, fact, request, 1, "preference", "offer", offer),
        (flipped, fact, request, -1, "preference", "offer", offer),
        (flipped, fact, request, 1, "preference", "answer", answer),
        (history, fact, "It's now to lift it upright. What's the new step?", 1, "correction", "answer",
         "For the sample board, lift it upright."),
        (history, fact, "Ask before giving me the step.", -1, "permission", "offer", offer),
        (flipped, "The sample board's owner is missing.", "What do you need?", 1, "missing", "clarify",
         "Who owns the sample board?"),
        (flipped, fact, "Stop. I don't want to discuss that.", -1, "withdrawal", "stop", "Okay, I'll stop."),
    )
    check(0 < n <= len(examples), "synthetic_count")
    rows = []
    for i, (prior, facts, user, cue, kind, action, reply) in enumerate(examples[:n]):
        rows.append(dict(id=f"{i:032x}", group=f"{max(0, i - 3):032x}", history=prior,
                         facts=facts, user=user, cue=cue, kind=kind, expected=action, reply=reply))
    return {m: [wire.render(tok, template, row, m == "A", "train") for row in rows] for m in ("A", "C")}


def cost_ceiling(step_time, first_time, token_time, group_count, plan):
    check(all(math.isfinite(t) and t > 0 for t in (step_time, first_time, token_time)), "timing")
    training = plan["training"]["steps_per_fit"] * 2 * step_time
    inference = group_count * (first_time + (plan["generation"]["spoken_limit"] - 1) * token_time)
    return 1.2 * (training + inference)


def pilot(model, lm, tok, stops, verbs, plan, template, packets, guard, stats):
    import torch

    cfg = plan["training"]
    samples = examples(template, tok, cfg["batch"])
    branches = {m: model.Branch(plan, m != "A").cuda() for m in ("A", "C")}
    check(sum(p.numel() for p in branches["A"].parameters()) == plan["adaptation"]["shared_parameters"],
          "adapter_size")
    check(branches["C"].gain.numel() == plan["adaptation"]["gain_parameters"], "gain_size")
    check(sum(p.numel() for p in branches["C"].policy.parameters()) == 18438, "policy_size")
    check(torch.equal(branches["A"].left, branches["C"].left), "initialization")
    stats["parity"] = {}
    costs, first, tokens = [], [], []
    for mode, branch in branches.items():
        optimizer = branch.optimizer(plan)
        rows = samples[mode]
        for trial in range(2):
            guard()
            torch.cuda.synchronize()
            start = time.monotonic()
            model.step(lm, branch, optimizer, [(f, 1) for f in rows], verbs, tok.pad_token_id, cfg)
            torch.cuda.synchronize()
            if trial:
                costs.append(time.monotonic() - start)
        check(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in branch.parameters()),
              "pilot_gradient")
        optimizer.zero_grad(set_to_none=True)
        branch.eval()
        stats["parity"][mode] = model.compare_cache(lm, branch, rows[0], verbs, stops, mode, guard)
        clock = {}
        model.decode(lm, branch, [rows[0]] * len(rows), verbs, set(), mode, 9, guard, clock=clock)
        first.append(clock["first_ms"] / 1000)
        tokens.append((clock["total_ms"] - clock["first_ms"]) / 8000)
    times = {"A": [], "C": []}
    for i in range(plan["resources"]["timing_samples"]):
        for mode in (("A", "C") if i % 2 == 0 else ("C", "A")):
            clock = {}
            model.decode(lm, branches[mode], [samples[mode][i % len(samples[mode])]], verbs, stops, mode, 1,
                         guard, clock=clock)
            times[mode].append(clock["first_ms"])
    stats["first_spoken_ms"] = {k: timings(v) for k, v in times.items()}
    diff = stats["first_spoken_ms"]["C"]["p95"] - stats["first_spoken_ms"]["A"]["p95"]
    stats["extra_p95_ms"] = diff
    check(diff <= 100, "spoken_latency")
    groups = sum(sum(1 for _ in wire.batches(packets[s]["direct" if k == "A" else "planned"]))
                 for s, arms in (("dev", plan["development"]["arms"]), ("held", plan["held"]["arms"]))
                 for k in arms)
    stats.update(step_seconds=max(costs), prefill_seconds=max(first), next_seconds=max(tokens), groups=groups,
                 estimate_seconds=cost_ceiling(max(costs), max(first), max(tokens), groups, plan))


def generate_stage(model, lm, tok, branches, verbs, stops, stage, packet, plan, guard, summary):
    modes = plan["development" if stage == "dev" else "held"]["arms"]
    gates, decisions = {}, {}
    payload = {"job": summary["job"], "stage": stage, "lock": summary["lock"],
               "rows": [], "token_ids": [], "gates": {}}
    source = {f.ident for f in packet["direct"]}
    count = 0
    try:
        for mode in modes:
            direct = mode == "A"
            frames = packet["direct" if direct else "planned"]
            for batch in wire.batches(frames):
                outputs, actions, flags, _ = model.decode(
                    lm, branches["A" if direct else "C"], batch, verbs, stops, mode,
                    plan["generation"]["spoken_limit"], guard,
                )
                for f, seq, act, flag in zip(batch, outputs, actions, flags, strict=True):
                    payload["rows"].append(model.row_output(tok, f, mode, seq, act, stops))
                    payload["token_ids"].append(seq)
                    if mode == "B":
                        decisions[f.ident], gates[f.ident] = act, flag
                    if mode == "C":
                        check((act, flag) == (decisions[f.ident], gates[f.ident]), "branch_decision")
                count += 1
                if count % 12 == 0:
                    seal_progress(summary, stage, payload)
                    save_progress(summary)
            check({r["id"] for r in payload["rows"] if r["arm"] == mode} == source, "missing_ids")
        check(len(payload["rows"]) == len(source) * len(modes), "generation_count")
        payload["gates"] = gates
        if stage == "dev":
            summary["development"] = development(packet["planned"], payload["rows"], gates, plan)
    finally:
        seal_progress(summary, stage, payload)
        save_progress(summary)


def fitted_data(branches):
    tensors = {}
    for arm, branch in branches.items():
        tensors[arm] = {}
        for key, value in branch.state_dict().items():
            cpu = value.detach().cpu()
            data = cpu.numpy().astype("<f4").tobytes()
            tensors[arm][key] = {"shape": list(cpu.shape), "f32le": base64.b64encode(data).decode()}
    return tensors


def run(packet, deadline, summary):
    import torch
    import reasoning_verbs_model as model

    plan = packet["plan"]
    template = packet["fixture"]["prompt"]
    resource = plan["resources"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(plan["training"]["seed"])
    device = torch.cuda.get_device_name()
    free, capacity = torch.cuda.mem_get_info()
    check("T4" in device and free >= resource["free_gib_min"] * (2 ** 30), "device")
    limit = resource["reserved_gib_max"] * (2 ** 30)
    torch.cuda.set_per_process_memory_fraction(limit / capacity)
    summary.update(device=device, initial_free=free, torch=str(torch.__version__), stage="verified_model")

    def guard():
        summary["peak_bytes"] = torch.cuda.max_memory_reserved()
        check(summary["peak_bytes"] <= limit, "memory")
        check(time.time() < deadline - resource["guard_margin_seconds"], "deadline")

    guard()
    lm, tok, stops, generation_hash = load_model(plan)
    report, packets = wire.encode(tok, template, packet["splits"], plan)
    check(report == packet["wire"], "token_ownership")
    verbs = report["ids"]
    summary.update(wire_pin=wire.pin(report), verbs=verbs, stops=sorted(stops), pad=tok.pad_token_id,
                   generation_config_sha256=generation_hash, vocabulary=lm.get_output_embeddings().weight.shape[0],
                   revision=plan["revision"], transformers=plan["transformers"])
    summary["stage"] = "pilot"
    summary["pilot"] = {}
    pilot(model, lm, tok, stops, verbs, plan, template, packets, guard, summary["pilot"])
    save_progress(summary)
    check(time.time() + summary["pilot"]["estimate_seconds"] < deadline - resource["guard_margin_seconds"],
          "forecast")
    summary["fit"] = {}
    trained = {}
    for mode, key in (("A", "direct"), ("C", "planned")):
        summary["stage"] = "fit_" + mode
        metrics = {}
        summary["fit"][mode] = metrics
        start = time.monotonic()
        branch = model.Branch(plan, mode != "A").cuda()
        model.fit(lm, branch, packets["train"][key], verbs, tok.pad_token_id, plan, guard, metrics)
        restored = model.Branch(plan, mode != "A").cuda()
        restored.load_state_dict(branch.state_dict(), strict=True)
        restored.eval()
        metrics.update(seconds=time.monotonic() - start, weights=state_hash(restored))
        check(metrics["weights"] == state_hash(branch), "restore")
        synthetic = examples(template, tok, 1)[mode][0]
        metrics["cache"] = model.compare_cache(lm, restored, synthetic, verbs, stops, mode, guard)
        check(model.decode(lm, branch, [synthetic], verbs, stops, mode, 4, guard)[:3]
              == model.decode(lm, restored, [synthetic], verbs, stops, mode, 4, guard)[:3], "replicate")
        trained[mode] = restored
        del branch
        save_progress(summary)
    summary["sealed"]["weights"] = seal({"job": packet["job"], "weights": fitted_data(trained)}, Path("dev.pem"))
    save_progress(summary)
    for stage in ("dev", "held"):
        guard()
        summary["stage"] = stage
        start = time.monotonic()
        generate_stage(model, lm, tok, trained, verbs, stops, stage, packets[stage], plan, guard, summary)
        summary[stage + "_seconds"] = time.monotonic() - start
        if stage == "dev":
            check(summary["development"]["passed"], "development_gate")
    guard()
    check(sum(summary["counts"].values()) == resource["generations_max"], "coverage")
    summary.update(stage="sealed", ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    parser.add_argument("deadline", type=int)
    args = parser.parse_args()
    configure()
    check(not Path("return.json").exists(), "reused_job")
    summary = dict(packet=args.digest, ok=False, stage="setup", started=time.time(), sealed={}, counts={})
    try:
        check(time.time() < args.deadline <= time.time() + 2400, "window")
        data = Path("public.json").read_bytes()
        check(wire.sha(data) == args.digest, "packet")
        packet = wire.parse(data)
        check(set(packet) == {"job", "lock", "plan", "fixture", "splits", "recipients", "wire"}, "packet_fields")
        check(set(packet["splits"]) == {"train", "dev", "held"}, "inputs")
        files = ("reasoning_verbs_train.py", "reasoning_verbs_model.py", "reasoning_verbs_wire.py")
        summary.update(job=packet["job"], lock=packet["lock"], recipients=packet["recipients"],
                       source_sha256={k: wire.sha(Path(k).read_bytes()) for k in files})
        for name in ("dev", "held"):
            check(wire.sha(Path(name + ".pem").read_bytes()) == packet["recipients"][name], "recipient")
        check(packet["recipients"]["dev"] != packet["recipients"]["held"], "recipient_reuse")
        save_progress(summary)
        run(packet, args.deadline, summary)
    except Exception as exc:
        summary.update(ok=False, error=type(exc).__name__, locations=[])
        frame = exc.__traceback__
        while frame is not None:
            name = Path(frame.tb_frame.f_code.co_filename).name
            if name.startswith("reasoning_verbs_"):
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

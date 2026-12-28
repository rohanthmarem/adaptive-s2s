import argparse
import sys
import time
from pathlib import Path

if __package__:
    from scripts import reasoning_binding_wire as wire
    from scripts import reasoning_links_train as prior
    from scripts import reasoning_records_wire as records
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reasoning_binding_wire as wire
    import reasoning_links_train as prior
    import reasoning_records_wire as records

check = wire.check
SOURCE = (*prior.SOURCE, "reasoning_records_wire.py", "reasoning_records_model.py",
          "reasoning_records_readout.py", "reasoning_records_train.py")
timings = prior.timings


def packet_valid(packet):
    check(set(packet) == {"job", "lock", "target", "plan", "recipients", "splits", "supervision", "wire",
                          "annotations"}, "packet_fields")
    check(packet["target"] == "dev" and wire.identity(packet["job"])
          and wire.re.fullmatch("[a-f0-9]{40}", packet["lock"])
          and set(packet["recipients"]) == {"dev"} and wire.DIGEST.fullmatch(packet["recipients"]["dev"]), "target")
    check(set(packet["supervision"]) == set(records.SUPERVISED)
          and set(packet["splits"]) == set(records.PARTITIONS), "labels")
    plan, public, report = packet["plan"], packet["splits"], packet["wire"]
    check(set(plan["splits"]) == set(public) and plan["isolation"]["no_held"] is True, "partitions")
    check(records.structure(public, packet["annotations"]) == report["structure"], "annotation_binding")
    check(wire.public_audit(public, plan)[1] == report["public"] and set(report["tokens"]) == set(public), "public_binding")
    for split, labels in packet["supervision"].items():
        records.labels(public[split], labels, split, plan)


def solve(model, policy, lm, tok, packet, packets, targets, guard, progress, checkpoint):
    device = next(lm.parameters()).device
    plan, splits, labels = packet["plan"], packet["splits"], packet["supervision"]
    metrics = {"prefill": {}}
    def extract(split):
        features, metrics["prefill"][split] = model.extract(
            lm, packets[split], plan, guard, lambda *args: progress(split, *args))
        return features

    def annotated(split):
        bank = extract(split)
        truth = model.teaching(splits[split], labels[split], packets[split], targets[split], bank, split, plan)
        return bank, truth

    def risks(split):
        index, _ = records.labels(splits[split], labels[split], split, plan)
        return extract(split), model.base.targets(index, packets[split].pairs, device)

    bank, truth = annotated("train")
    heads, metrics["fit"] = model.fit(bank, truth, plan, guard, lambda *args: progress("fit", *args))
    del bank, truth
    metrics["audit"] = model.audit(heads, *annotated("audit"), plan, guard)
    rules, metrics["calibration"] = policy.fit_risk(heads, *risks("risk"), plan, guard)
    rules, metrics["selection"] = policy.calibrate(heads, *risks("calibration"), rules, plan, guard)
    policy.validate(rules, plan)
    frozen = model.pack(heads, rules)
    checkpoint(frozen, metrics)
    restored, reload_rules = model.restore(frozen, plan, device)
    metrics["state"] = wire.pin(frozen)
    dev = extract("dev")
    guard()
    start = time.monotonic()
    output, ranks = policy.predict(restored, dev, reload_rules, packets["dev"], plan)
    metrics["prediction_seconds"] = time.monotonic() - start
    check((output, ranks) == policy.predict(heads, dev, rules, packets["dev"], plan), "prediction_replay")
    wire.prediction_index(splits["dev"], output, plan["arms"])
    del dev
    measurement = policy.cost(restored, reload_rules, plan, device, guard)
    cold = policy.cold_cost(restored, reload_rules, plan, lm, tok, splits["audit"], guard)
    for kind, groups in (measurement["milliseconds"] | {"cold": cold}).items():
        metrics[kind] = {k: timings(v) for k, v in groups.items()}
    metrics["cache_bytes"] = measurement["cache_bytes"]
    values = measurement["milliseconds"]["cached"]
    metrics["delta_ms"] = {k: timings([x - y for x, y in zip(values["records"], v, strict=True)])
                           for k, v in values.items() if k != "records"}
    metrics["raw"] = measurement | {"cold": cold}
    return output, ranks, metrics


def run(packet, deadline, summary):
    import torch
    import reasoning_records_model as model
    import reasoning_records_readout as policy

    plan = packet["plan"]
    runtime = plan["runtime"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(plan["training"]["seed"])
    free, capacity = torch.cuda.mem_get_info()
    device = torch.cuda.get_device_name()
    check("T4" in device and free >= runtime["minimum_free_gib"] * 2 ** 30, "device")
    limit = runtime["max_reserved_gib"] * 2 ** 30
    torch.cuda.set_per_process_memory_fraction(limit / capacity)
    summary.update(device=device, initial_free=free, torch=str(torch.__version__), stage="load_model")

    def guard():
        summary["peak_bytes"] = torch.cuda.max_memory_reserved()
        check(summary["peak_bytes"] <= limit, "memory")
        check(time.time() < deadline - runtime["deadline_margin"], "deadline")

    guard()
    lm, tok = prior.load_model(plan)
    report, packets, targets = records.encode(tok, packet["splits"], packet["annotations"], plan)
    check(report == packet["wire"], "token_ownership")
    summary.update(wire_pin=wire.pin(report), revision=plan["revision"], transformers=plan["transformers"],
                   stage="verified", steps={}, projections={})
    cert = Path("dev.pem")
    prior.save_progress(summary)

    def progress(stage, step, total, elapsed):
        guard()
        summary["stage"] = stage
        summary["steps"][stage] = step
        if step not in (1, 4, 12, total) and step % 24:
            return
        overhead = {"train": 300, "fit": 110, "audit": 75, "risk": 55, "calibration": 40, "dev": 25}
        forecast = 1.5 * (elapsed / step) * (total - step) + overhead[stage]
        summary["projections"][stage] = dict(observed=elapsed, remaining=forecast, total=total)
        if step >= min(12, total):
            check(time.time() + forecast < deadline - runtime["deadline_margin"], "forecast")
        prior.save_progress(summary)

    def encrypted(name, payload):
        guard()
        check(wire.sha(cert.read_bytes()) == packet["recipients"]["dev"], "recipient")
        identity = {k: packet[k] for k in ("job", "lock", "target")}
        summary["sealed"][name] = prior.seal(identity | payload, cert)
        prior.save_progress(summary)

    def checkpoint(snapshot, metrics):
        summary["state"] = wire.pin(snapshot)
        encrypted("checkpoint", dict(weights=snapshot, metrics=metrics))

    rows, ranks, metrics = solve(model, policy, lm, tok, packet, packets, targets, guard, progress, checkpoint)
    guard()
    check(summary["state"] == metrics["state"], "state")
    summary.update(stage="seal", count=len(rows))
    encrypted("dev", dict(rows=rows, ranks=ranks, metrics=metrics))
    guard()
    summary.update(ok=True, stage="sealed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    parser.add_argument("deadline", type=int)
    args = parser.parse_args()
    prior.configure()
    check(not Path("return.json").exists(), "reused_job")
    summary = dict(packet=args.digest, ok=False, started=time.time(), stage="setup", sealed={})
    try:
        check(time.time() < args.deadline <= time.time() + 900, "window")
        data = Path("public.json").read_bytes()
        check(wire.sha(data) == args.digest, "packet")
        packet = wire.parse(data)
        packet_valid(packet)
        sources = {name: wire.sha(Path(name).read_bytes()) for name in SOURCE}
        summary.update(job=packet["job"], lock=packet["lock"], recipients=packet["recipients"],
                       source_sha256=sources, target="dev")
        check(wire.sha(Path("dev.pem").read_bytes()) == packet["recipients"]["dev"], "recipient")
        prior.save_progress(summary)
        run(packet, args.deadline, summary)
        check(sources == {k: wire.sha(Path(k).read_bytes()) for k in SOURCE}
              and wire.sha(Path("public.json").read_bytes()) == args.digest, "source_drift")
    except Exception as exc:
        summary.update(ok=False, error=type(exc).__name__, locations=[])
        frame = exc.__traceback__
        while frame is not None:
            name = Path(frame.tb_frame.f_code.co_filename).name
            if name.startswith(("reasoning_records_", "reasoning_links_", "reasoning_binding_")):
                summary["locations"].append([name, frame.tb_lineno])
            frame = frame.tb_next
        if isinstance(exc, wire.Rejected):
            summary["reason"] = str(exc)[:48]
    finally:
        summary["finished"] = time.time()
        prior.save_progress(summary)
    if not summary["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

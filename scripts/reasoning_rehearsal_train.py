import argparse
import sys
import time
from pathlib import Path

if __package__:
    from scripts import reasoning_binding_wire as wire
    from scripts import reasoning_links_train as prior
    from scripts import reasoning_rehearsal as r
    from scripts import reasoning_rehearsal_score as score
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reasoning_binding_wire as wire
    import reasoning_links_train as prior
    import reasoning_rehearsal as r
    import reasoning_rehearsal_score as score

check = wire.check
SOURCE = (*prior.SOURCE, "reasoning_rehearsal.py", "reasoning_rehearsal_reader.py",
          "reasoning_rehearsal_model.py", "reasoning_rehearsal_learn.py", "reasoning_rehearsal_score.py",
          "reasoning_rehearsal_replay.py", "reasoning_rehearsal_train.py")


def packet_valid(packet):
    check(set(packet) == {"job", "lock", "target", "plan", "recipients", "splits", "supervision", "wire"},
          "packet_fields")
    check(packet["target"] == "dev" and wire.identity(packet["job"])
          and wire.re.fullmatch("[a-f0-9]{40}", packet["lock"])
          and set(packet["recipients"]) == {"dev"} and wire.DIGEST.fullmatch(packet["recipients"]["dev"]), "target")
    plan, public, report = packet["plan"], packet["splits"], packet["wire"]
    check(plan["isolation"]["no_held"] is True and plan["training"]["seed"] == 291213 and
          list(plan["learners"]) == ["edits", "links", "unlinked", "pointer", "lexical"], "registration")
    check(set(report) == {"public", "tokens"} and set(report["tokens"]) == set(public), "token_scope")
    check(r.validate_splits(public, packet["supervision"], plan) == report["public"], "split_binding")


def solve(model, learn, replay, lm, tok, packet, packets, guard, progress, checkpoint):
    device = next(lm.parameters()).device
    plan, splits, labels = packet["plan"], packet["splits"], packet["supervision"]
    metrics = {"prefill": {}}

    def extract(split):
        features, metrics["prefill"][split] = model.extract(
            lm, packets[split], plan, guard, lambda *args: progress(split, *args))
        return features

    def predict(heads, bank, split):
        return replay.predict(heads, bank, splits[split], packets[split][2], plan, guard)

    train = extract("train")
    heads, metrics["fit"] = learn.fit(train, splits["train"], labels["train"], packets["train"][2], plan, guard,
                                      lambda *args: progress("fit", *args))
    del train
    audit = extract("audit")
    audit_records = predict(heads, audit, "audit")
    score.predictions(splits["audit"], audit_records, plan)
    metrics["audit"] = score.state_metrics(splits["audit"], labels["audit"], audit_records, plan)
    metrics["timing"] = replay.timing(heads, audit, splits["audit"], packets["audit"][2], plan, guard, lm, tok)
    del audit
    calibration = extract("calibration")
    predictions = predict(heads, calibration, "calibration")
    cuts = score.cuts(splits["calibration"], labels["calibration"], predictions, plan)
    metrics["calibration"] = cuts
    del calibration
    frozen = model.pack(heads, cuts, plan)
    metrics["state"] = wire.pin(frozen)
    checkpoint(frozen, metrics | {"replay": {"audit": audit_records, "calibration": predictions}})
    restored, reloaded = model.restore(frozen, plan, device)
    check(cuts == reloaded and wire.pin(model.pack(restored, reloaded, plan)) == metrics["state"], "state_replay")
    dev = extract("dev")
    guard()
    start = time.monotonic()
    output = predict(restored, dev, "dev")
    metrics["prediction_seconds"] = time.monotonic() - start
    check(output == predict(heads, dev, "dev"), "prediction_replay")
    score.predictions(splits["dev"], output, plan)
    return output, metrics


def run(packet, deadline, summary):
    import torch
    import reasoning_rehearsal_model as model
    import reasoning_rehearsal_learn as learn
    import reasoning_rehearsal_replay as replay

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
    report, packets = r.encode(tok, packet["splits"], plan)
    check(report == packet["wire"]["tokens"], "token_ownership")
    summary.update(wire_pin=wire.pin(packet["wire"]), revision=plan["revision"], transformers=plan["transformers"],
                   stage="verified", steps={}, projections={})
    cert = Path("dev.pem")
    prior.save_progress(summary)

    def progress(stage, step, total, elapsed):
        guard()
        summary["stage"] = stage
        summary["steps"][stage] = step
        if step not in (1, 4, 12, total) and step % 24:
            return
        overhead = {"train": 300, "fit": 150, "audit": 110, "calibration": 60, "dev": 35}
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
        check(len(wire.raw(summary)) <= runtime["max_return_mib"] * 2 ** 20, "result_size")
        prior.save_progress(summary)

    def checkpoint(snapshot, metrics):
        summary["state"] = wire.pin(snapshot)
        encrypted("checkpoint", dict(weights=snapshot, metrics=metrics))

    rows, metrics = solve(model, learn, replay, lm, tok, packet, packets, guard, progress, checkpoint)
    guard()
    check(summary["state"] == metrics["state"], "state")
    summary.update(stage="seal", count=len(rows))
    encrypted("dev", dict(rows=rows, metrics=metrics))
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
            if name.startswith(("reasoning_rehearsal", "reasoning_links_", "reasoning_binding_")):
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

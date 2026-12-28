import copy
import subprocess
import tempfile
from itertools import product
from pathlib import Path

from scripts import reasoning_binding_toy as base
from scripts import reasoning_binding_wire as wire
from scripts import reasoning_records_decoder as adapter
from scripts import reasoning_records_job as job
from scripts import reasoning_records_score as score
from scripts import reasoning_records_train as train
from scripts import reasoning_records_wire as records
from scripts import reasoning_verbs_proof as proof

check = wire.check


def toy_inputs(split):
    structured = split in records.STRUCTURED
    grids = 2 if structured else 1
    rows, labels, annotations = [], [], {}
    counts = dict.fromkeys(wire.KINDS, 0)
    scenes = set()

    def add(scene, kind, key, variant=0, binding=0, content=0, index=0):
        scenes.add(scene)
        parts = [split, str(scene), ("links", "maps")[variant]]
        spans = []
        group = wire.pin([split, scene, kind, key])[:32]
        active = kind != "invalid"
        def append(token, role, pair, sign=0, status=-1):
            start = len(" ".join(parts)) + 1
            parts.append(token)
            spans.append([start, start + len(token), role, pair, sign, 0, 0, status])

        append("live" if active else ("prior", "other")[index % 2], 3 + index % 2, -1, status=int(active))
        decision = {-1: "abstain", 1: "abstain"}
        choices = (("red", "blue"), ("square", "circle"))[variant]
        for slot in range(1 if kind == "partial" else 2):
            low = slot ^ binding
            move = slot ^ content if content < 2 else content - 2
            if kind == "partial":
                low, move = index % 2, index // 2 % 2
            append(("north", "south")[low], 1, slot, 1 - 2 * low)
            append(choices[move], 2, slot)
            if active:
                decision[1 - 2 * low] = wire.SLOTS[move]
        history = " ".join(parts)
        rule = binding ^ content if kind == "inverse" else 0
        latest = wire.ACTIONS[index % 4] if kind == "override" else "read"
        for cue in (-1, 1):
            ident = wire.pin([history, latest, cue])[:32]
            rows.append(dict(id=ident, cue=cue, facts=f"{split} item {scene}", user=f"{split} {latest} {scene}",
                             history=history))
            labels.append(dict(id=ident, group=group, kind=kind, rule=rule, variant=variant if kind == "inverse" else 0,
                               expected=latest if kind == "override" else decision[cue]))
            if structured and cue == -1:
                axes = [variant, binding, content] if kind in ("inverse", "same") else None
                annotations[ident] = {"spans": spans, "axes": axes}

    for n in range(grids):
        for v, b, j in product(range(2), range(2), range(4 if structured else 1)):
            if j < 2:
                add(n, "inverse", j, v, b, j)
            else:
                add(n, "same", (v, b, j), v, b, j)
        if structured:
            for kind, count in (("partial", 2), ("invalid", 2), ("override", 4)):
                for i in range(count):
                    add(n, kind, i, index=count * n + i)
    if not structured:
        for kind, count in (("same", 2), ("partial", 4), ("invalid", 1), ("override", 4)):
            for i in range(count):
                add(len(scenes), kind, i, content=(2 + i) if kind == "same" else 0, index=i)
    for name in counts:
        counts[name] = len({r["group"] for r in labels if r["kind"] == name})
    shape = dict(counts, unique=len(rows) // 2, rows=len(rows), worlds=len(scenes))
    return rows, labels, annotations, shape


def packet(plan, recipient):
    config = copy.deepcopy(plan)
    tok = base.Tokenizer()
    config["adapter"]["ids"] = list(tok.markers.values())
    config["features"]["width"] = 16
    config["training"].update(world_batch=2, epochs=2, steps=2)
    config["runtime"].update(history_tokens=8, warmups=1, timing_pairs=2, prefill_pairs=2)
    config["prompt"] = dict(system="Read words", history="Index {history}", latest="Current {facts} {user}")
    for name in ("structure", "records"):
        config[name].update(hidden=16, heads=2, depth=1, edge_width=4, relative=4)
    config["records"]["query_width"] = 4
    public, supervision, graphs = {}, {}, {}
    for split in records.PARTITIONS:
        public[split], key, graph, config["splits"][split] = toy_inputs(split)
        if split in records.SUPERVISED:
            supervision[split] = key
        if split in records.STRUCTURED:
            graphs[split] = graph
    report, packets, targets = records.encode(tok, public, graphs, config)
    record = dict(job="a" * 32, lock="b" * 40, target="dev", plan=config, recipients={"dev": recipient}, wire=report,
                  splits=public, supervision=supervision, annotations=graphs)
    record = wire.parse(wire.raw(record))
    train.packet_valid(record)
    return record, packets, targets, tok


def exercise(torch, model, plan):
    heads = model.Heads(plan).eval()
    for control in records.MATCHED[1:]:
        baseline = list(heads.records.parameters())
        other = list(getattr(heads, control).parameters())
        check(all(a is not b and torch.equal(a, b) for a, b in zip(baseline, other, strict=True)), "initialization")
    sample = model.Features(torch.randn(2, 6, 16), torch.ones(2, 6, dtype=torch.bool), torch.randn(2, 16),
                            torch.randn(2, 16), torch.randn(2, 6, 16), torch.randn(2, 6, 16))
    with torch.no_grad():
        neutral = heads.predict(sample, "records")
        before, tags = heads.records.write(sample)
        _, other = heads.opposite.write(sample, "opposite")
        check(torch.equal(neutral.logits, heads.predict(sample, "replay").logits)
              and torch.equal(neutral.logits, heads.predict(sample, "placebo").logits)
              and not torch.equal(tags[-1], other[-1]), "normalization")
        anchors = model.anchor_mask(tags[0].argmax(-1))
        check(torch.equal(before.valid, anchors)
              and not bool(neutral.pointer[..., :-1].masked_select(~anchors[:, None]).any()), "unmarked_value")
        no_spans = torch.zeros_like(sample.mask, dtype=torch.long)
        empty, _ = heads.records.write(sample, spans=no_spans)
        rejected = heads.records.read(empty, sample.latest)
        check(bool((rejected.logits.argmax(-1) == 2).all()), "no_directive")
        sample.latest.fill_(0)
        after = heads.write(sample, "records")
        check(all(torch.equal(v, vars(after)[k]) for k, v in vars(before).items()), "current_bypass")
        words = sample.words.clone()
        sample.words.zero_()
        different = heads.write(sample, "records")
        check(torch.equal(before.key, different.key) and torch.equal(before.evidence, different.evidence)
              and not torch.equal(before.value, different.value), "value_bypass")
        sample.words.copy_(words)
        neutral = heads.predict(sample, "uniform").logits
        check(torch.equal(neutral[:, 0], neutral[:, 1]), "uniform")
        for arm in ("links", "unlinked"):
            old = getattr(heads, arm)(sample, arm)[0]
            check(torch.equal(old, heads.predict(sample, arm).logits), "matched_links")
        pos = torch.arange(6)
        delta = pos[None, :] - pos[:, None]
        inside = torch.tensor([[False, True, True, False, True, True]]).expand(2, -1)
        first = heads.records.values(sample.words, inside, delta)
        sample.words[:, :4].zero_()
        last = heads.records.values(sample.words, inside, delta)
        check(torch.equal(first[:, -1], last[:, -1]), "value_locality")


def delivery(folder, packet, checkpoint, answer):
    identity = {k: packet[k] for k in ("job", "lock", "target")}
    sealed = {k: train.prior.seal(identity | v, folder / "dev.pem")
              for k, v in (("dev", answer), ("checkpoint", checkpoint))}
    result = dict(recipients=packet["recipients"], state=wire.pin(checkpoint["weights"]), sealed=sealed)
    for name, target in (("dev", answer), ("checkpoint", checkpoint)):
        check(job.unseal(folder, packet, result, name) == identity | target, "custody")
    with tempfile.TemporaryDirectory() as scratch:
        other = Path(scratch).resolve()
        wrong = proof.recipient(other, "dev")
        check(wrong != packet["recipients"]["dev"], "recipient")
        try:
            proof.decrypt(other, "dev", {"recipients": {"dev": wrong}, "sealed": {"dev": sealed["dev"]}})
        except (subprocess.CalledProcessError, proof.wire.Rejected):
            return
    check(False, "wrong_recipient")


def cached(torch, lm, tok, heads, rules, plan, rows, decisions):
    session = object()
    for row in rows[:8]:
        memory = adapter.write(lm, tok, heads, plan, history=row["history"], session=session)
        def step(cue=row["cue"], active=session, confirmed=True):
            return adapter.decide(lm, tok, heads, rules, plan, memory, facts=row["facts"], user=row["user"],
                                  cue=cue, session=active, confirmed=confirmed)

        answer = step()
        check((answer.action, answer.route) == decisions[row["id"], "records"], "adapter")
        check(all(d.route != "preference" for d in (step(None), step(active=object()), step(confirmed=False))),
              "session")
    with torch.no_grad():
        for action in wire.ACTIONS:
            decision = adapter.Decision(action, "text")
            prefix = [7, 8, 9]
            sequence = torch.tensor([prefix + [decision.marker(tok, plan), 15]])
            direct = lm.model(input_ids=sequence, use_cache=False).last_hidden_state
            with adapter.conditioned(lm, tok, decision, plan, prefix) as state:
                check(torch.allclose(state.last_hidden_state[:, -1], direct[:, -2], atol=1e-6), "marker")
                tail = lm.model(input_ids=sequence[:, -1:], use_cache=True, cache=state.cache)
                check(torch.allclose(tail.last_hidden_state[:, -1], direct[:, -1], atol=1e-6), "cache_tail")
        with adapter.conditioned(lm, tok, adapter.Decision("abstain", "abstain"), plan, [7]) as state:
            check(state is None, "abstain")


def no_op(*args):
    return None


def diagnostic(plan):
    import torch
    from scripts import reasoning_records_model as model
    from scripts import reasoning_records_readout as readout

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(238)
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch).resolve()
        record, packets, annotations, tok = packet(plan, proof.recipient(folder, "dev"))
        small = record["plan"]
        lm = base.tiny().cpu()
        original = [p.clone() for p in lm.parameters()]
        exercise(torch, model, small)
        frozen = []
        def checkpoint(state, metrics):
            check("dev" not in metrics["prefill"], "early_dev")
            frozen.append(dict(weights=state, metrics=copy.deepcopy(metrics)))

        def run():
            rows, ranks, metrics = train.solve(model, readout, lm, tok, record, packets, annotations,
                                               no_op, no_op, checkpoint)
            check(metrics["state"] == wire.pin(frozen[-1]["weights"]), "state")
            job.checked_metrics(record, dict(started=0., finished=1., peak_bytes=1), {"metrics": metrics})
            job.checkpoint_match(frozen[-1], metrics)
            return rows, ranks, metrics

        rows, ranks, metrics = run()
        again, other, replay = run()
        check(again == rows and ranks == other and metrics["state"] == replay["state"] and len(frozen) == 2,
              "determinism")
        delivery(folder, record, frozen[0], dict(rows=rows, ranks=ranks, metrics=metrics))
        heads, rules = model.restore(frozen[0]["weights"], small, "cpu")
        public = record["splits"]["dev"]
        predictions = wire.prediction_index(public, rows, small["arms"])
        pairs = score.ablations(public, predictions)
        cached(torch, lm, tok, heads, rules, small, public, predictions)
        check(all(torch.equal(a, b) for a, b in zip(original, lm.parameters(), strict=True))
              and not any(layer._forward_hooks for layer in lm.model.layers), "backbone")
        return dict(synthetic=True, replay=True, deterministic_fit=True, custody=True, marker_cache=True, controls=True,
                    ablation_pairs=pairs, steps=metrics["fit"]["steps"], predictions=len(rows), device="cpu",
                    state_sha256=metrics["state"], rows_sha256=wire.pin(rows))

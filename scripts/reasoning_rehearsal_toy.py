import copy
import tempfile
from pathlib import Path

from scripts import reasoning_binding_toy as base
from scripts import reasoning_rehearsal as r
from scripts import reasoning_rehearsal_data as data
from scripts import reasoning_rehearsal_reader as reader
from scripts import reasoning_rehearsal_train as train
from scripts import reasoning_verbs_proof as proof

check = r.check
wire = r.wire


class Tokenizer:
    all_special_ids = (0, 1)

    def apply_chat_template(self, messages, **kwargs):
        return "USER " + messages[-1]["content"] + " END"

    def __call__(self, text, **kwargs):
        marks = r.positions(text)
        return dict(input_ids=[2 + int(wire.pin(text[a:b])[:6], 16) % 126 for a, b in marks],
                    offset_mapping=marks)


def miniature(original):
    plan = copy.deepcopy(original)
    plan["features"].update(width=16)
    plan["structure"].update(hidden=16, heads=2, edge_width=8)
    plan["training"].update(epochs=2, world_batch=2, steps=2)
    plan["runtime"].update(warmups=1, timing_pairs=2, prefill_pairs=1)
    plan["splits"].update(train=2, audit=1, calibration=1, dev=1)
    public, labels = {}, {}
    number = 12345
    for name, worlds in plan["splits"].items():
        public[name] = []
        for _ in range(worlds):
            for row, turns, request, meta, values in data.make_world("train", number, plan):
                public[name].append(row)
                if name != "dev":
                    key = data.key_for(row, turns, request, meta, values, plan)
                    labels.setdefault(name, []).append(key)
            number += 1
    return dict(plan=plan, splits=public, supervision=labels)


def custody(snapshot, output):
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory).resolve()
        recipient = proof.recipient(folder, "dev")
        for obj in (snapshot, output):
            sealed = train.prior.seal(obj, folder / "dev.pem")
            result = dict(sealed={"dev": sealed}, recipients={"dev": recipient})
            check(proof.decrypt(folder, "dev", result) == wire.parse(wire.raw(obj)), "toy_roundtrip")
            result["recipients"]["dev"] = "0" * 64
            try:
                proof.decrypt(folder, "dev", result)
            except ValueError:
                continue
            raise wire.Rejected("recipient_mismatch")


def diagnostic(original):
    import torch
    from scripts import reasoning_rehearsal_job as job
    from scripts import reasoning_rehearsal_learn as learn
    from scripts import reasoning_rehearsal_model as model
    from scripts import reasoning_rehearsal_replay as replay

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(original["training"]["seed"])
    lengths = (1, 7, 8, 9, 36)
    mask = torch.arange(36)[None] < torch.tensor(lengths)[:, None]
    values = torch.zeros(len(lengths), 4, 36)
    scores = model.spans(values, values, mask, torch.zeros(4, 8))
    for i, n in enumerate(lengths):
        expected = {a * 8 + b - a - 1 for a in range(n) for b in range(a + 1, min(n, a + 8) + 1)}
        for row in scores[i]:
            check(set(torch.where(row > -1e3)[0].tolist()) == expected, "contiguous_support")
    fake = miniature(original)
    tok, lm, plan = Tokenizer(), base.tiny(), fake["plan"]
    public, labels = fake["splits"], fake["supervision"]
    tokens, packets = r.encode(tok, public, plan)
    fake["wire"] = {"tokens": tokens}
    state, recorded = {}, {}

    def checkpoint(snapshot, metrics):
        check("dev" not in metrics["prefill"] and wire.pin(snapshot) == metrics["state"], "premature_inference")
        state.update(snapshot)
        recorded.update(copy.deepcopy(metrics))

    def guard():
        check(not torch.is_grad_enabled() or not lm.training, "toy_frozen")

    rows, metrics = train.solve(model, learn, replay, lm, tok, fake, packets, guard, lambda *_: None, checkpoint)
    check(wire.pin(state) == metrics["state"] and len(rows) == len(public["dev"]), "checkpoint")
    result = dict(peak_bytes=0, started=0., finished=1.)
    parcel = {"metrics": recorded, "weights": state}
    verified = job.checked_metrics(fake, result, {"metrics": metrics}, parcel)
    check(verified["state"] == metrics["state"], "local_replay")
    bank, _ = model.extract(lm, packets["train"], plan, guard)
    second, fit = learn.fit(bank, public["train"], labels["train"], packets["train"][2], plan, guard)
    check(model.pack(second, state["calibration"], plan) == state, "toy_deterministic")
    restored, calibration = model.restore(state, plan, "cpu")
    event = public["dev"][0]
    cut = calibration["edits"]["cut"]
    client = reader.Reader.from_checkpoint(lm, tok, state, metrics["state"], plan, session="toy", authorized=True)
    check(sum(p.numel() for p in client.heads.parameters()) == restored.sizes()["edits"], "active_parameters")
    check(not hasattr(client.heads, "pointer"), "comparison_isolation")
    for i, turn in enumerate(event["turns"]):
        check(client.confirm(turn, session="toy", speaker="user", confirmed=True), "callable_write")
        check(client.state.trace() == rows[0]["trace"][i][1], "callable_trace")
    cached = client.decide(event["current"], session="toy", ratio=event["ratio"], valid=event["valid"])
    check(cached == reader.select(*rows[0]["arms"]["edits"], cut), "callable_read")
    client.revoke()
    check(client.state.count == 0 and not client.enabled, "session_revoke")
    check(set(rows[0]["arms"]) == set(original["arms"]), "controls")
    custody(state, rows)
    return dict(custody=True, replay=True, deterministic_fit=True, local_replay=True, callable_reader=True, controls=True,
                steps=fit["steps"], output_rows=len(rows), fake_width=16, toy_checkpoint=wire.pin(state),
                span_positions_verified=scores.numel())

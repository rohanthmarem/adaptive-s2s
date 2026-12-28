import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import reasoning_binding_wire as wire
from scripts import reasoning_links_decoder as decoder
from scripts import reasoning_links_train as train
from scripts import reasoning_links_wire as links
from scripts.reasoning_binding_toy import Tokenizer, local_tokenizer, tiny
from scripts.reasoning_links_data import compose, numbered, phrase

check = wire.check


def example(tag, kind, j, rule, variant):
    low, high = 1 - rule, rule
    if kind == "same":
        low = high = j % 2
    prefix = phrase(tag + " " + (("~discard", "~retire")[j % 2] if kind == "invalid" else "mine"),
                    4 if kind == "invalid" else 3)
    if kind == "partial":
        pair = (j // 2) % 2
        pace = 1 if j % 2 else -1
        return compose("{s} {p} means {v}", s=prefix,
                       p=phrase("red" if pace == 1 else "blue", 1, 0, pace),
                       v=phrase(("go", "check")[pair], 2, 0)), {
            pace: wire.SLOTS[pair], -pace: "abstain"
        }
    template = "{s} {p} then {a} and {q} then {b}" if not variant else "{s} {b} for {q} but {a} for {p}"
    text = compose(template, s=prefix, p=phrase("red", 1, 0, 1), q=phrase("blue", 1, 1, -1),
                   a=phrase(("go", "check")[high], 2, 0), b=phrase(("go", "check")[low], 2, 1))
    if kind == "invalid":
        return text, dict.fromkeys((-1, 1), "abstain")
    if kind == "override":
        return text, dict.fromkeys((-1, 1), wire.ACTIONS[j % 4])
    return text, {1: wire.SLOTS[high], -1: wire.SLOTS[low]}


def synthetic(split):
    tag = dict(train="alpha", calibration="beta", dev="gamma", held="delta")[split]
    train_group = ("inverse", "same", "same", "partial", "partial", "invalid", "invalid", *("override",) * 4)
    other = ("inverse", "same", "same", *("partial",) * 4, "invalid", *("override",) * 4)
    worlds = [train_group] * 4 if split == "train" else [(k,) for k in other]
    public, private, annotations = [], [], {}
    counts = dict.fromkeys(wire.KINDS, 0)
    for i, world in enumerate(worlds):
        facts = f"{tag} panel {i}"
        for kind in world:
            j = counts[kind]
            counts[kind] += 1
            group = wire.pin([tag, kind, j])[:32]
            request = ("act", "wait", "inquire", "finish")[j % 4] if kind == "override" else "resume"
            user = f"{tag} item {i} {request}"
            for variant in range(2 if kind == "inverse" else 1):
                for rule in range(2 if kind == "inverse" else 1):
                    speech, values = example(tag, kind, j, rule, variant)
                    if split == "train":
                        annotations[wire.pin(speech.text)] = list(numbered(speech.spans))
                    for cue in (-1, 1):
                        ident = wire.pin([group, variant, rule, cue])[:32]
                        public.append(dict(id=ident, facts=facts, user=user, history=speech.text, cue=cue))
                        if split in ("train", "calibration"):
                            private.append(dict(id=ident, group=group, kind=kind, rule=rule,
                                                variant=variant, expected=values[cue]))
    shape = counts | dict(worlds=len(worlds), rows=len(public), unique=len(public) // 2)
    return public, private, annotations, shape


def packet(plan, target="dev", weights=None):
    names = ("train", "calibration", "dev") if target == "dev" else ("held",)
    data = {name: synthetic(name) for name in names}
    reduced = plan | {
        "training": plan["training"] | dict(epochs=6, world_batch=2, step_count=12, link_lr=.003),
        "structure": plan["structure"] | dict(hidden=16, heads=2, depth=1, edge_width=8, relative=4),
        "features": {"width": 16},
        "adapter": plan["adapter"] | dict(ids=[1, 2, 3, 4]),
        "runtime": plan["runtime"] | dict(timing_pairs=4),
        "splits": {name: data[name][3] for name in names},
    }
    template = {"system": "Select.", "user": "{facts}\n{user}\nEarlier user words: {history}"}
    tok = Tokenizer()
    public = {name: data[name][0] for name in names}
    supervision = {name: data[name][1] for name in names if name != target}
    graph = data["train"][2] if target == "dev" else None
    report, packets, aligned = links.encode(tok, template, public, graph, reduced)
    record = dict(job="a" * 32, lock="b" * 40, recipients={target: "c" * 64}, target=target,
                  splits=public, supervision=supervision, weights=weights, annotations=graph,
                  plan=reduced, wire=report, template=template)
    train.packet_valid(record)
    return record, packets, aligned, tok


def custody(plan):
    from scripts import reasoning_links_job as job
    from scripts import reasoning_verbs_proof as proof

    record, _, _, _ = packet(plan)
    rows = [dict(id=r["id"], arm=a, action="abstain", route="abstain")
            for r in record["splits"]["dev"] for a in plan["arms"]]
    identity = {k: record[k] for k in ("job", "lock", "target")}
    weights = {"state": {"sample": {"shape": [2], "data": "AAAAAAAAAAA="}}, "temperatures": {"sample": 1}}
    metrics = {"state": wire.pin(weights)}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        issued = {name: proof.recipient(folder, name) for name in ("dev", "held")}
        check(issued["dev"] != issued["held"], "recipients")
        record["recipients"] = {"dev": issued["dev"]}
        plain = {"dev": identity | {"rows": rows, "metrics": metrics},
                 "checkpoint": identity | {"weights": weights, "metrics": {}}}
        sealed = {name: train.seal(body, folder / "dev.pem") for name, body in plain.items()}
        result = dict(recipients=record["recipients"], sealed=sealed, state=metrics["state"])
        for name, body in plain.items():
            check(job.unseal(folder, record, result, name) == body, "encrypted_round_trip")
        try:
            proof.decrypt(folder, "held", {"recipients": issued, "sealed": {"held": sealed["dev"]}})
        except (ValueError, subprocess.CalledProcessError):
            pass
        else:
            raise wire.Rejected("wrong_recipient")
    check(not folder.exists(), "test_material")
    return True


def no_op(*args):
    return None


def controlled(torch, model, plan):
    cfg = plan["calibration"]
    gate = torch.eye(5)[[0, 0, 0, 0, 0, 0, 1, 2, 3, 4]]
    slots = torch.eye(3)[torch.tensor([[0, 1]] * len(gate))]
    gate[2] = torch.tensor([.44, .25, .1, .1, .11])
    slots[3, 0] = torch.tensor([.75, .125, .125])
    slots[4, 1] = torch.tensor([0., 0., 1.])
    cue = torch.tensor([-1, 1, 1, -1, 1, 0, 0, -1, 1, 1])

    def decide(name):
        current, proposed = model.diagnostic(gate, slots, name)
        return model.base.decide(current, proposed, cue, cfg).tolist()

    check(decide("") == [[0, 0], [1, 0], [4, 2], [4, 2], [4, 2], [4, 2],
                         [0, 1], [1, 1], [2, 1], [3, 1]], "policy")
    check(decide("raw")[2:4] == [[1, 0], [0, 0]] and decide("gate_only")[2:4] == [[4, 2], [0, 0]]
          and decide("slot_only")[2:4] == [[1, 0], [4, 2]] and decide("slot")[-1] == [1, 0], "threshold_paths")
    gate[0] = torch.tensor([.32, .02, .03, .08, .55])
    check(decide("")[0] == [4, 2] and decide("raw")[0] == [3, 1], "uncertain_override")
    role = torch.randn(1, 4, 5)
    polarity = torch.randn(1, 4, 2)
    negated = torch.randn(1, 4)
    mask = torch.ones((1, 4), dtype=torch.bool)
    edges = torch.zeros((1, 4, 4))
    edges[0, 0, 3] = edges[0, 1, 2] = 7
    target = torch.tensor([[[1, 0, -1, 0], [1, 1, 1, 1], [2, 1, 0, 0], [2, 0, 0, 0]]])
    renamed = target.clone()
    renamed[..., 1] = 1 - target[..., 1]

    def loss(affinity, y):
        return model.auxiliary((role, polarity, negated, affinity), y, mask, plan["training"])

    correct = loss(edges, target)
    check(torch.equal(correct, loss(edges, renamed)) and correct < loss(edges.flip(1), target), "edge_objective")


def mechanism(torch, model, plan):
    arms = model.Heads(plan).eval()
    for p, q in zip(arms.links.parameters(), arms.unlinked.parameters(), strict=True):
        check(torch.equal(p, q) and p.data_ptr() != q.data_ptr(), "matched_initialization")
    words, mid = torch.randn(2, 2, 5, 16)
    mask = torch.ones((2, 5), dtype=torch.bool)
    features = model.Features(words, mask, words[:, 2], words[:, 0], mid)
    noise = torch.full((2, 3, 16), 250.)
    wider = model.Features(torch.cat((words, noise), dim=1), torch.nn.functional.pad(mask, (0, 3)),
                           features.latest, features.lexical, torch.cat((mid, -noise), dim=1))
    features.validate()
    wider.validate()
    with torch.no_grad():
        links_y, links_aux = arms.links(features, "links")
        other_y, other_aux = arms.unlinked(features, "unlinked")
        check(all(torch.equal(a, b) for a, b in zip(links_aux, other_aux, strict=True)), "extra_supervision")
        check(not torch.allclose(links_y, other_y, atol=1e-7), "inactive_links")
        for arm in ("links", "unlinked", "nearest", "binding", "end", "lexical", "latest"):
            check(torch.allclose(arms.slots(arm, features), arms.slots(arm, wider), atol=1e-5), "padding")
        arms.links.tag.weight[5:7].zero_()
        arms.links.tag.bias[5:7].zero_()
        check(torch.allclose(arms.links(features, "links")[0], arms.links(features, "unlinked")[0], atol=1e-6),
              "collapse_on_equal_conditions")
    controlled(torch, model, plan)


def compare_p19(torch, model, lm, record, packets, heads):
    frames, pairs = packets["train"]
    plan = record["plan"]
    features = model.extract(lm, frames, plan, no_op)[0]
    with torch.no_grad():
        inputs = torch.tensor([frames[0].prompt])
        first, _ = lm.model.layers[0](lm.get_input_embeddings()(inputs), 0)
        direct = model.base.normalize(first[0, frames[0].start:frames[0].stop])
        check(torch.allclose(direct, features.middle[0, :len(direct)], atol=2e-6), "middle_tap")
    order, truth = train.schedule_and_targets(model, record["splits"]["train"], record["supervision"]["train"],
                                              pairs, "train", plan, features.latest.device)
    common = model.base.Features(features.history, features.mask, features.latest, features.lexical)
    original, _ = model.base.fit(common, truth, order, plan, no_op)
    for arm in ("binding", "gate"):
        primary = getattr(heads, arm).parameters()
        reference = getattr(original, arm).parameters()
        check(all(torch.equal(a, b) for a, b in zip(primary, reference, strict=True)), "p19_drift")


def cache_check(torch, lm, tok, plan):
    prefix = [8, 13, 7]
    invoked = []

    @contextmanager
    def connected(model, action, enabled):
        check(model is lm and action.tolist() == [1] and enabled.tolist() == [1], "connection")
        invoked.append("start")
        try:
            yield
        finally:
            invoked.append("exit")

    branch = SimpleNamespace(connected=connected)
    blocked = decoder.Decision("abstain", "abstain")
    with decoder.conditioned(lm, tok, blocked, plan, prefix, branch=branch) as empty:
        check(empty is None and not invoked, "missing_marker")
    decision = decoder.Decision("offer", "preference")
    marker = decision.marker(tok, plan)
    direct = lm.model(input_ids=torch.tensor([prefix + [marker, 12]]), use_cache=False).last_hidden_state
    with decoder.conditioned(lm, tok, decision, plan, prefix, branch=branch) as state:
        check(invoked == ["start"] and torch.allclose(direct[:, -2], state.last_hidden_state[:, -1], atol=1e-6),
              "marker")
        tail = lm.model(input_ids=torch.tensor([[12]]), use_cache=True, cache=state.cache)
        check(torch.allclose(tail.last_hidden_state[:, 0], direct[:, -1], atol=1e-6), "continuation")
    check(invoked == ["start", "exit"], "release_branch")
    original = lm.model.forward

    def hf_style(input_ids, use_cache, past_key_values=None):
        output = original(input_ids=input_ids, use_cache=use_cache, cache=past_key_values)
        return SimpleNamespace(last_hidden_state=output.last_hidden_state, past_key_values=output.cache)

    with patch.object(lm.model, "forward", hf_style):
        with decoder.conditioned(lm, tok, decision, plan, prefix) as state:
            check(torch.allclose(direct[:, -2], state.last_hidden_state[:, -1], atol=1e-6), "past_key_values")


def diagnostic(plan):
    import torch
    from scripts import reasoning_links_job as job
    from scripts import reasoning_links_model as model
    from scripts.reasoning_links_score import ablation_check

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(532)
    record, packets, targets, tokenizer = packet(plan)
    reduced = record["plan"]
    lm = tiny().cpu()
    original = [x.clone() for x in lm.parameters()]
    mechanism(torch, model, reduced)
    states = []
    sample = dict(started=0., finished=1., peak_bytes=1)

    def fit():
        rows, metrics = train.solve(model, lm, record, packets, targets, no_op, no_op,
                                    lambda state, _: states.append(state))
        check(wire.pin(states[-1]) == metrics["state"], "toy_model")
        job.checked_metrics(record, sample, {"metrics": metrics})
        return rows, metrics

    first, metrics = fit()
    second, replay = fit()
    check(first == second and len(states) == 2 and states[0] == states[1] and metrics["state"] == replay["state"],
          "determinism")
    restored, temperatures = model.restore(states[0], reduced, "cpu")
    compare_p19(torch, model, lm, record, packets, restored)
    decisions = wire.prediction_index(record["splits"]["dev"], first, plan["arms"])
    pairs = ablation_check(record["splits"]["dev"], decisions)
    for row in record["splits"]["dev"][:8]:
        parameters = dict(zip(wire.FIELDS, wire.context(row), strict=True))
        answer = decoder.decide(lm, tokenizer, restored, temperatures, reduced, record["template"],
                                cue=row["cue"], **parameters)
        check((answer.action, answer.route) == decisions[row["id"], "links"], "adapter_prediction")
        unknown = decoder.decide(lm, tokenizer, restored, temperatures, reduced, record["template"],
                                 cue=None, **parameters)
        check(unknown.route != "preference", "missing_cue")
    cache_check(torch, lm, tokenizer, reduced)
    later, inputs, annotations, _ = packet(plan, target="held", weights=states[0])
    count = len(states)
    outputs, saved = train.solve(model, lm, later, inputs, annotations, no_op, no_op,
                                 lambda state, _: states.append(state))
    job.checked_metrics(later, sample, {"metrics": saved})
    check(len(states) == count and not later["supervision"] and saved["state"] == metrics["state"], "refit")
    check(all(torch.equal(before, after) for before, after in zip(original, lm.parameters(), strict=True))
          and not any(layer._forward_hooks for layer in lm.model.layers), "backbone_change")
    return dict(synthetic=True, replay=True, deterministic_fit=True, marker_cache=True, p19_equal=True,
                matched_initialization=True, ablation_pairs=pairs, fixed_state=True, train_steps=metrics["fit"]["steps"],
                parameters=metrics["fit"]["parameters"], dev_predictions=len(first), replay_predictions=len(outputs),
                state_sha256=metrics["state"], rows_sha256=wire.pin(first), device="cpu")

import hashlib
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from scripts import reasoning_binding_wire as wire

check = wire.check


def local_tokenizer(plan):
    import transformers
    from transformers import AutoTokenizer

    wire.check(transformers.__version__ == plan["transformers"], "transformers")
    wire.check(os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1", "offline")
    folder = Path(__file__).resolve().parents[1] / "out/encoder_v6/qwen/0.8B" / plan["revision"]
    wire.check(set(plan["tokenizer"]) == {"chat_template.jinja", "config.json", "tokenizer.json",
                                          "tokenizer_config.json"}, "asset_scope")
    with tempfile.TemporaryDirectory() as tmp:
        for name, digest in plan["tokenizer"].items():
            h = hashlib.sha256()
            with (folder / name).open("rb") as source, (Path(tmp) / name).open("xb") as dest:
                while data := source.read(1024 * 1024):
                    h.update(data)
                    dest.write(data)
            wire.check(h.hexdigest() == digest, "asset_sha")
        return AutoTokenizer.from_pretrained(tmp, local_files_only=True, trust_remote_code=False)


def custody(plan):
    import subprocess
    from scripts import reasoning_binding_job as job
    from scripts import reasoning_binding_train as train
    from scripts import reasoning_verbs_proof as proof

    record, _ = packet(plan)
    rows = [dict(id=r["id"], arm=arm, action="abstain", route="abstain")
            for r in record["splits"]["dev"] for arm in plan["arms"]]
    identity = {k: record[k] for k in ("target", "job", "lock")}
    weights = {"state": {"toy": {"shape": [2], "data": "AAAAAAAAAAA="}}, "temperatures": {"toy": 1}}
    metrics = {"state": wire.pin(weights)}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        recipients = {name: proof.recipient(folder, name) for name in ("dev", "held")}
        check(recipients["dev"] != recipients["held"], "test_keys")
        record["recipients"] = {"dev": recipients["dev"]}
        payloads = {"dev": identity | {"rows": rows, "metrics": metrics},
                    "checkpoint": identity | {"weights": weights, "metrics": {}}}
        sealed = {name: train.seal(value, folder / "dev.pem") for name, value in payloads.items()}
        result = dict(recipients=recipients, sealed=sealed, state=wire.pin(weights))
        for name, payload in payloads.items():
            check(job.unseal(folder, record, result, name) == payload, "sealed_round_trip")
        try:
            proof.decrypt(folder, "held", {"recipients": recipients, "sealed": {"held": sealed["dev"]}})
        except (ValueError, subprocess.CalledProcessError):
            pass
        else:
            raise wire.Rejected("wrong_recipient")
    check(not folder.exists(), "temporary_material")
    return True


class Tokenizer:
    all_special_ids = [125, 126, 127]
    markers = {"Answer": 1, "Offer": 2, "Ask": 3, "Stop": 4}

    def __init__(self):
        self.vocabulary = {"<|im_end|>": 127}

    def encode(self, word, add_special_tokens):
        check(not add_special_tokens, "tokenizer")
        return [self.markers[word]]

    def decode(self, ids):
        check(len(ids) == 1, "marker_count")
        return list(self.markers)[ids[0] - 1]

    def convert_tokens_to_ids(self, token):
        check(token == "<|im_end|>", "role_separator")
        return 127

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        check(not tokenize and add_generation_prompt and not enable_thinking, "template")
        return "".join(r["content"] + "<|im_end|>\n" for r in messages) + "assistant"

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        check(not add_special_tokens and return_offsets_mapping, "tokenizer_offsets")
        tokens = list(re.finditer(r"<\|im_end\|>|[A-Za-z0-9']+|[^\s]", text))
        ids = [self.vocabulary.setdefault(m[0], 4 + len(self.vocabulary)) for m in tokens]
        check(len(self.vocabulary) < 120, "toy_vocabulary")
        return {"input_ids": ids, "offset_mapping": [m.span() for m in tokens]}


def toy_inputs(split):
    training = split == "train"
    controls = ("same", "same", "partial", "partial", "invalid", "invalid", *("override",) * 4)
    counts = {"inverse": 1, "same": 2, "partial": 4, "invalid": 1, "override": 4}
    groups = [("inverse", *controls)] * 4 if training else [(k,) for k, n in counts.items() for _ in range(n)]
    public, private = [], []
    kind_counts = dict.fromkeys(wire.KINDS, 0)
    nonce = {"train": 1, "calibration": 2, "dev": 3, "held": 4}[split] * 10000
    for i, kinds in enumerate(groups):
        facts = f"{split} sample {i}"
        for k in kinds:
            j = kind_counts[k]
            kind_counts[k] += 1
            group = f"{nonce + 5000 + len(public):032x}"
            latest = "resume" if k != "override" else ("tell", "offer", "clarify", "stop")[j % 4]
            user = f"{split} request {i} {latest}"
            for variant in range(2 if k == "inverse" else 1):
                for rule in range(2 if k == "inverse" else 1):
                    if k in ("inverse", "override"):
                        choices = ("explain", "ask") if not rule else ("ask", "explain")
                        text = f"fast {choices[0]} slow {choices[1]}"
                        if variant:
                            text = f"when slow {choices[1]} when fast {choices[0]}"
                    elif k == "same":
                        text = "both " + ("explain" if not j % 2 else "ask")
                    elif k == "partial":
                        text = ("quick" if j % 2 else "slow") + (" explain" if (j // 2) % 2 else " ask")
                    else:
                        text = "no rule" if j % 2 else "obsolete"
                    history = f"{split} context {text}"
                    for cue in (-1, 1):
                        ident = f"{nonce + len(public):032x}"
                        if k == "inverse":
                            expected = "answer" if (cue == 1) == (rule == 0) else "offer"
                        elif k == "same":
                            expected = wire.SLOTS[j % 2]
                        elif k == "partial" and (cue == 1) == bool(j % 2):
                            expected = "answer" if (j // 2) % 2 else "offer"
                        elif k == "override":
                            expected = wire.ACTIONS[j % 4]
                        else:
                            expected = "abstain"
                        public.append(dict(id=ident, facts=facts, user=user, history=history, cue=cue))
                        private.append(dict(id=ident, group=group, kind=k, variant=variant, rule=rule, expected=expected))
    return public, private, kind_counts | dict(rows=len(public), worlds=len(groups), unique=len(public) // 2)


def packet(plan, target="dev", weights=None):
    from scripts import reasoning_binding_train as train

    names = ("train", "calibration", "dev") if target == "dev" else ("held",)
    data = {k: toy_inputs(k) for k in names}
    reduced = plan | dict(
        features={"width": 16},
        training=plan["training"] | {"epochs": 6, "world_batch": 2, "lr": .01},
        runtime=plan["runtime"] | {"timing_pairs": 4},
        splits={k: x[2] for k, x in data.items()},
        adapter=plan["adapter"] | {"ids": list(Tokenizer.markers.values())},
    )
    template = {"system": "Read in order.", "user": "Objects: {facts}\nNow: {user}\nEarlier user words: {history}"}
    splits = {k: x[0] for k, x in data.items()}
    report, packets = wire.encode(Tokenizer(), template, splits, reduced)
    record = dict(job="a" * 32, lock="b" * 40, target=target, recipients={target: "c" * 64}, plan=reduced,
                  template=template, splits=splits, weights=weights, wire=report,
                  supervision={k: x[1] for k, x in data.items() if k != target})
    train.packet_valid(record)
    return record, packets


def tiny():
    import torch
    from torch import nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Linear(16, 24)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(24, 16)

        def forward(self, x, past):
            y = self.mlp.down_proj(torch.tanh(self.up(x)))
            state = y.cumsum(dim=1) + past
            return x + state.tanh() * 0.4, state[:, -1:].clone()

    class Body(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer(), Layer()])
            self.words = nn.Embedding(128, 16)

        def forward(self, input_ids, use_cache, cache=None):
            x = self.words(input_ids)
            states = [0] * len(self.layers) if cache is None else cache
            for i, layer in enumerate(self.layers):
                x, states[i] = layer(x, states[i])
            return SimpleNamespace(last_hidden_state=x, cache=states if use_cache else None)

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Body()
            self.out = nn.Linear(16, 128)

        def get_input_embeddings(self):
            return self.model.words

        def get_output_embeddings(self):
            return self.out

    return LM().eval().requires_grad_(False)


def policy_checks(torch, model, plan):
    cfg = plan["calibration"]
    gate = torch.eye(5)[[0, 1, 2, 3, 4, 0, 0, 0, 0, 0]]
    gate[7] = .2
    slots = torch.eye(3)[torch.tensor([[0, 1]] * 10)]
    slots[6, 0] = torch.tensor([.75, .125, .125])
    slots[8, 1] = torch.tensor([0., 0., 1.])
    cues = torch.tensor([-1, -1, 1, -1, 1, 0, -1, 1, 1, 1])
    chosen = model.decide(gate, slots, cues, cfg).tolist()
    check(chosen == [[0, 0], [0, 1], [1, 1], [2, 1], [3, 1], [4, 2], [4, 2], [4, 2], [4, 2], [1, 0]],
          "gate")
    slots[0, 0, 0] = torch.nan
    check(model.decide(gate[:1], slots[:1], cues[:1], cfg).tolist() == [[4, 2]], "nonfinite")
    check(model.temperature(torch.zeros(6, 2), torch.tensor([0, 1] * 3), cfg)["value"] == .5, "calibration_tie")
    targets = torch.tensor([[[1, 0], [0, 1], [1, 0], [0, 1], [2, 2]]])
    logits = 5 * torch.nn.functional.one_hot(targets, 3).float()
    correct = model.paired_loss(logits, targets, .25)
    wrong = model.paired_loss(logits.flip(1), targets, .25)
    flipped = model.paired_loss(logits.flip(2), targets.flip(2), .25)
    check(correct < wrong and torch.allclose(flipped, correct), "rank_orientation")


def attention_checks(torch, model, heads, temperatures, plan):
    base = torch.randn(2, 3, 16)
    pad = torch.cat([base, torch.full((2, 4, 16), 500.)], dim=1)
    original = model.Features(base, torch.ones(2, 3, dtype=torch.bool), base[:, 1], base[:, 0])
    wider = model.Features(pad, torch.tensor([[True] * 3 + [False] * 4] * 2), base[:, 1], base[:, 0])
    original.validate()
    wider.validate()
    for arm in ("binding", "end", "mean", "orientation", "scrambled", "latest", "lexical"):
        check(torch.allclose(heads.slots(arm, original), heads.slots(arm, wider), atol=1e-6), "pad_leak")
    regular = model.probabilities(heads, original, temperatures, "binding")[1]
    muted = model.probabilities(heads, original, temperatures, "mute")[1]
    reverse = model.probabilities(heads, original, temperatures, "reversed")[1]
    check(torch.equal(regular.flip(1), reverse) and torch.equal(muted[:, 0], muted[:, 1]), "paired_ablation")
    unknown = model.select_one(heads, original.rows([0]), temperatures, None, plan["calibration"])
    check(unknown[1] != "preference", "missing_signal")
    saved = model.pack(heads, temperatures)
    next(iter(saved["state"].values()))["shape"] = [1]
    try:
        model.restore(saved, plan, "cpu")
    except wire.Rejected:
        return
    raise wire.Rejected("state_corruption")


def decoder_checks(torch, lm, heads, temperatures, record):
    from scripts import reasoning_binding_decoder as decoder

    tok = Tokenizer()
    plan = record["plan"]
    public = record["splits"]["dev"][0]
    sample = {name: public[name] for name in (*wire.FIELDS, "cue")}
    actual = decoder.decide(lm, tok, heads, temperatures, plan, record["template"], **sample)
    check(wire.valid_move(actual.action, actual.route), "adapter")
    with decoder.conditioned(None, None, decoder.Decision("abstain", "abstain"), plan, None) as result:
        check(result is None, "abstain_cache")
    events = []

    class Branch:
        @contextmanager
        def connected(self, active, action, enabled):
            check(active is lm and enabled.tolist() == [1], "branch")
            events.append(action.item())
            yield
            events.append(None)

    prompt = (11, 17, 19, 27)
    maximum = 0
    for i, action in enumerate(wire.ACTIONS):
        decision = decoder.Decision(action, "preference" if i < 2 else "text")
        marker = decision.marker(tok, plan)
        with decoder.conditioned(lm, tok, decision, plan, prompt, branch=Branch()) as state:
            check(events[-1] == i, "branch_scope")
            follow = lm.model(input_ids=torch.tensor([[28]]), use_cache=True, cache=state.cache)
            full = lm.model(input_ids=torch.tensor([prompt + (marker, 28)]), use_cache=False)
            for cached, pos in ((state, -2), (follow, -1)):
                delta = (cached.last_hidden_state[:, 0] - full.last_hidden_state[:, pos]).abs()
                maximum = max(float(delta.max()), maximum)
        check(events[-1] is None, "branch_cleanup")
    check(maximum < 2e-5, "cache_mismatch")
    return maximum


def diagnostic(plan):
    import torch
    from scripts import reasoning_binding_job as job
    from scripts import reasoning_binding_model as model
    from scripts import reasoning_binding_train as train

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(77)
    lm = tiny()
    immutable = {k: t.clone() for k, t in lm.state_dict().items()}
    record, frames = packet(plan)
    local = record["plan"]
    policy_checks(torch, model, local)
    saved, prior, state = [], None, None

    def checkpoint(weights, metrics):
        saved.append(wire.parse(wire.raw(weights)))

    def idle(*args):
        return None

    for _ in range(2):
        rows, metrics = train.solve(model, lm, record, frames, idle, idle, checkpoint)
        fit = metrics["fit"]
        check(sum(fit["last"].values()) < sum(fit["first"].values()), "learning")
        check(fit["parameters"]["binding"] == 83 and fit["parameters"]["end"] == 102, "parameters")
        if prior is not None:
            check(prior == rows and state == saved[-1], "determinism")
        state, prior = saved[-1], rows
    timing = {"peak_bytes": 1, "started": 1., "finished": 2.}
    job.checked_metrics(record, timing, {"metrics": metrics})
    heads, temperatures = model.restore(state, local, "cpu")
    attention_checks(torch, model, heads, temperatures, local)
    drift = decoder_checks(torch, lm, heads, temperatures, record)
    frozen, packets = packet(plan, "held", state)

    def forbidden(*args):
        raise wire.Rejected("held_fit")

    second, later = train.solve(model, lm, frozen, packets, idle, idle, forbidden)
    check("fit" not in later and "calibration" not in later and metrics["state"] == later["state"], "no_refit")
    job.checked_metrics(frozen, timing, {"metrics": later})
    check(not any(p.grad is not None for p in lm.parameters()) and
          all(torch.equal(immutable[k], v) for k, v in lm.state_dict().items()), "backbone_changed")
    return dict(torch=str(torch.__version__), replay=True, deterministic_fit=True, no_refit=True,
                marker_cache=True, marker_max_error=drift, fit_steps=metrics["fit"]["steps"],
                loss_sum_first=sum(fit["first"].values()), loss_sum_last=sum(fit["last"].values()),
                widths=fit["parameters"], rows=len(prior), synthetic_replay_rows=len(second),
                attention_mask=True, routing=True, unchanged_backbone=True)

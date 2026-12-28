import hashlib
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from scripts import reasoning_verbs_wire as wire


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


def custody():
    import subprocess
    from scripts import reasoning_verbs_proof as proof
    from scripts import reasoning_verbs_train as train

    sample = {"job": "temporary", "rows": [{"reply": "Fixture with a line break\nand a quote \"."}]}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        recipients = {name: proof.recipient(folder, name) for name in ("dev", "held")}
        wire.check(recipients["dev"] != recipients["held"], "test_keys")
        sealed = train.seal(sample, folder / "dev.pem")
        result = {"recipients": recipients, "sealed": dict(dev=sealed, held=sealed)}
        wire.check(proof.decrypt(folder, "dev", result) == sample, "custody")
        try:
            proof.decrypt(folder, "held", result)
        except (ValueError, subprocess.CalledProcessError):
            pass
        else:
            raise ValueError("wrong_recipient")
    wire.check(not folder.exists(), "temporary_material")
    return True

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
            self.words = nn.Embedding(59, 16)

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
            self.out = nn.Linear(16, 59)

        def get_output_embeddings(self):
            return self.out

    return LM().eval().requires_grad_(False)


def diagnostic(plan):
    import torch
    from torch.nn import functional as F
    from scripts import reasoning_verbs_model as model

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(77)
    cfg = plan["training"] | {"micro": 2, "vocab_chunk": 3, "adapter_lr": .008, "policy_lr": .01}
    shape = plan["adaptation"] | {"input": 24, "output": 16, "layers": [0, 1, 2]}
    local = plan | {"adaptation": shape, "training": cfg}
    lm = tiny()
    verbs = [1, 2, 3, 4]
    frames = [wire.Frame(str(i), tuple(range(5, 11 + (i % 3))), 2, 4, [-1, 1][i % 2],
                         i % 4, int(i < 2), str(i), "toy", (20 + i, 21 + i, 58)) for i in range(8)]
    sample = torch.tensor([frames[0].prompt])
    initial = lm.model(sample, False).last_hidden_state.clone()
    result = {}
    for planned, mode in [(False, "A"), (True, "C")]:
        branch = model.Branch(local, planned)
        with branch.connected(lm):
            wire.check(torch.equal(lm.model(sample, False).last_hidden_state, initial), "init")
        optimizer = branch.optimizer(local)
        records = [(f, 1) for f in frames]
        costs = [model.step(lm, branch, optimizer, records, verbs, 0, cfg) for _ in range(8)]
        wire.check(float(costs[-1].sum()) < float(costs[0].sum()), "learning")
        wire.check(not any(p.grad is not None for p in lm.parameters()), "frozen")
        wire.check(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                       for p in branch.parameters()), "gradient")
        wire.check(torch.equal(lm.model(sample, False).last_hidden_state, initial), "detach")
        checkpoint = {name: t.detach().clone() for name, t in branch.state_dict().items()}
        fresh = model.Branch(local, planned)
        fresh.load_state_dict(checkpoint)
        fresh.eval()
        flags = [1] * len(frames)
        spoken, _ = model.teach(lm, fresh, frames, flags, verbs, 0, 3)
        oracle = []
        for frame in frames:
            marker = (verbs[frame.action],) if planned else ()
            x = frame.prompt + marker
            offset = len(x) - 1
            losses = []
            for token in frame.target:
                with fresh.connected(lm, torch.tensor([offset]), torch.tensor([frame.action]), torch.ones(1)):
                    hidden = lm.model(torch.tensor([x]), False).last_hidden_state
                logits = lm.out(hidden[:, -1])
                losses.append(F.cross_entropy(logits, torch.tensor([token])))
                x += (token,)
            oracle.append(torch.stack(losses).mean())
        error = float((spoken - torch.stack(oracle)).abs().max().detach())
        wire.check(error < 2e-6, "objective")
        parity = model.compare_cache(lm, fresh, frames[0], verbs, set(), mode, lambda: None)
        wire.check(parity["max_logit_drift"] < 2e-5, "cache_drift")
        result[mode] = dict(parity=parity, loss_error=error, first=costs[0].tolist(), last=costs[-1].tolist())
        reduced = local | {"training": cfg | {"batch": 2, "steps_per_fit": 8}}
        reference = None
        for _ in range(2):
            candidate = model.Branch(reduced, planned)
            report = {}
            model.fit(lm, candidate, frames, verbs, 0, reduced, lambda: None, report)
            wire.check(report["steps"] == 8 and len(report["losses"]) == 2, "fit_steps")
            if reference is not None:
                wire.check(all(torch.equal(reference[key], value) for key, value in candidate.state_dict().items()),
                           "replicate_fit")
            reference = candidate.state_dict()
        result[mode].update(deterministic_fit=True, fit_steps=report["steps"])
        if not planned:
            continue
        zero = torch.zeros(1, dtype=torch.long)
        one = torch.ones_like(zero)
        with fresh.connected(lm, torch.tensor([4]), zero, one):
            modified = lm.model(sample, False).last_hidden_state
        wire.check(torch.equal(modified[:, :4], initial[:, :4]) and not torch.equal(modified, initial), "boundary")
        gains = fresh.corrections(torch.arange(4), torch.ones(4))
        wire.check(torch.equal(fresh.corrections(torch.arange(4), torch.zeros(4)), torch.ones_like(gains)), "unity")
        wire.check((gains.mean(1) - 1).abs().max() < 1e-6 and (gains - 1).abs().max() > 0, "centering")
        probe = replace(frames[0], action=-1, eligible=-1, target=())
        args = lm, fresh, [probe], verbs, set()
        b = model.decode(*args, "B", 3, lambda: None)
        c = model.decode(*args, "C", 3, lambda: None)
        swapped = model.decode(*args, "permute", 3, lambda: None)
        wire.check(b[1:3] == c[1:3] == swapped[1:3], "tied_policy")
        try:
            model.decode(*args, "oracle", 3, lambda: None)
        except ValueError as exception:
            wire.check(str(exception) == "no_oracle", "missing_oracle_check")
        else:
            raise ValueError("oracle_leak")
    scores = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.], [1., 0., 0., 0.],
                           [0., 0., 1., 0.], [0., 0., 0., 1.]])
    choice = model.Policy.choose(scores, torch.tensor([1, 1, -1, 1, 1]), torch.tensor([3, -3, -3, 3, 3]),
                                 torch.ones(5))
    wire.check(choice.tolist() == [0, 1, 0, 2, 3], "gated_reversal")
    return result | {"torch": str(torch.__version__), "gated_reversal": True}

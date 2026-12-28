import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts import reasoning_requests_job as job
from scripts.reasoning_requests import ROOT, key, require
from scripts.reasoning_requests_train import Sequence, batches, embed, encrypt, generate, loss, render


def local_tokenizer(plan):
    import transformers
    from transformers import AutoTokenizer

    require(transformers.__version__ == plan["transformers"], "version")
    folder = ROOT / "out/encoder_v6/qwen/0.8B" / plan["revision"]
    require(set(plan["tokenizer"]) == {"config.json", "tokenizer.json", "tokenizer_config.json",
                                       "chat_template.jinja"}, "local_allowlist")
    with tempfile.TemporaryDirectory() as temp:
        for name, expected in plan["tokenizer"].items():
            digest = hashlib.sha256()
            with (folder / name).open("rb") as source, (Path(temp) / name).open("xb") as target:
                while block := source.read(2**20):
                    digest.update(block)
                    target.write(block)
            require(digest.hexdigest() == expected, "tokenizer_pin")
        return AutoTokenizer.from_pretrained(temp, local_files_only=True, trust_remote_code=False)


def tokenizer_check(plan):
    require(os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1", "offline")
    tokenizer = local_tokenizer(plan)
    data = json.loads(job.packet(plan, "0" * 64, "0" * 64, "0" * 32))["data"]
    fit, test = plan["train"], plan["stress"]
    train = [render(tokenizer, data["system"], r, True) for r in data["train"]]
    stress = [render(tokenizer, data["system"], r, False) for r in data["prompts"]]
    lengths = [r.length(fit["slots"]) + len(r.target) for r in train]
    sizes = [r.length(fit["slots"]) for r in stress]
    groups = list(batches(stress, fit["slots"], test["batch"]))
    unique = Counter((r.tokens, r.cue) for r in stress)
    within = (max(lengths) <= fit["token_cap_including_target"] and max(sizes) <= test["input_cap"]
              and len(unique) == 288 and len(train) == 96 and len(stress) == 480)
    return dict(within_budget=within, checked_assets=len(plan["tokenizer"]), version=plan["transformers"],
                training_max=max(lengths), input_max=max(sizes), target_max=max(len(r.target) for r in train),
                training_tokens=sum(lengths) * fit["epochs"], prefill_tokens=sum(sizes),
                unique=len(unique), groups=len(groups), full_batches=sum(len(g) == test["batch"] for g in groups),
                train_token_pin=key([(r.tokens, r.slot, r.cue, r.target) for r in train]),
                stress_token_pin=key([(r.ident, r.tokens, r.slot, r.cue) for r in stress]))


def validate():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    word = torch.nn.Embedding.from_pretrained(torch.eye(7))
    head = torch.nn.Linear(7, 7, bias=False)
    head.weight.requires_grad_(False).copy_(torch.eye(7))

    def body(inputs_embeds, use_cache, cache=None):
        last = torch.zeros_like(inputs_embeds[:, 0]) if cache is None else cache
        frames = []
        for token in inputs_embeds.unbind(dim=1):
            last = last * .75 + token
            frames.append(last)
        return SimpleNamespace(last_hidden_state=torch.stack(frames, dim=1), cache=last if use_cache else None)

    model = SimpleNamespace(model=body, get_input_embeddings=lambda: word, get_output_embeddings=lambda: head)
    codes = torch.zeros(2, 4, 7)
    codes[0, :, 1] = 1
    codes[1, :, 2] = 1
    codes.requires_grad_(True)
    train = [
        Sequence("x", (5, 4, 6), 2, 0, (1, 4, 3)),
        Sequence("y", (5, 6), 1, 1, (2, 3)),
        Sequence("z", (5, 4, 6), 2, 1, (2, 2, 4, 3)),
    ]
    batch = loss(model, codes, train)
    actual = torch.autograd.grad(batch, codes)[0]
    expected = []
    for row in train:
        prefix = [word.weight[i] for i in row.tokens]
        prefix[row.slot:row.slot] = codes[row.cue].unbind()
        per_token = []
        for token in row.target:
            logits = sum(x * (.75 ** i) for i, x in enumerate(reversed(prefix)))
            per_token.append(logits.logsumexp(0) - logits[token])
            prefix.append(word.weight[token])
        expected.append(torch.stack(per_token).mean())
    oracle = torch.stack(expected).mean()
    grad_error = (actual - torch.autograd.grad(oracle, codes)[0]).abs().max().item()
    loss_error = (batch - oracle).detach().abs().item()
    require(loss_error < 1e-6 and grad_error < 1e-6 and bool(actual.abs().sum((1, 2)).gt(0).all()), "gradient")
    probes = [Sequence(str(i), (5, 4, 6), 2, i, ()) for i in (0, 1, "mean", None)]
    longest = probes[:-1]
    bare = embed(model, codes, probes[-1])
    require(len(bare) == 3 and torch.equal(bare, word.weight[[5, 4, 6]]), "bare")
    tokens, _ = generate(model, codes, longest, {2}, 4, lambda: None)
    require(tokens == [[1] * 4, [2], [1] * 4], "greedy_stop")
    for row, ids in zip(longest, tokens, strict=True):
        history = embed(model, codes, row)
        for token in ids:
            fresh = body(history[None, ...], False).last_hidden_state[0, -1]
            require(fresh.argmax().item() == token, "cache")
            history = torch.cat((history, word.weight[[token]]))
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        job.recipient(folder)
        sample = b"synthetic test payload"
        sealed = encrypt(sample, folder / "recipient.pem")
        require(sample not in sealed and job.decrypt(folder, sealed) == sample, "seal")
    return {"loss_error": loss_error, "gradient_error": grad_error, "tokens": sum(map(len, tokens)),
            "bare": True, "seal": True, "torch": str(torch.__version__)}

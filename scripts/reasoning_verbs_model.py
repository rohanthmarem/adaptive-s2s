import math
from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from scripts.reasoning_verbs_wire import FLIP, MOVES, check, schedule
else:
    from reasoning_verbs_wire import FLIP, MOVES, check, schedule


def features(hidden, frames):
    index = torch.arange(len(frames), device=hidden.device)
    columns = []
    for offsets in ([f.history_end for f in frames], [f.user_end for f in frames], [len(f.prompt) - 1 for f in frames]):
        x = hidden[index, torch.tensor(offsets, device=index.device)].detach().float()
        columns.append(x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6))
    return torch.cat(columns, dim=1)


class Policy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(6, 3 * width))
        self.bias = nn.Parameter(torch.zeros(6))

    def forward(self, lm, hidden, frames, verbs):
        device = hidden.device
        rows = torch.arange(len(frames), device=device)
        pos = torch.tensor([len(f.prompt) - 1 for f in frames], device=device)
        with torch.no_grad():
            base = lm.get_output_embeddings()(hidden[rows, pos]).float()[:, list(verbs)]
            x = features(hidden, frames)
        y = F.linear(x, self.weight, self.bias)
        return base + y[:, :4], y[:, 4], y[:, 5]

    @staticmethod
    def adjusted(scores, slope, cue):
        delta = slope * cue
        return scores[:, :2] + torch.stack((delta, -delta), dim=1)

    @staticmethod
    def choose(scores, gate, slope, cue):
        text = scores.argmax(-1)
        proposed = Policy.adjusted(scores, slope, cue).argmax(-1)
        return torch.where((text < 2) & (gate >= 0), proposed, text)

    @staticmethod
    def loss(scores, gate, slope, frames):
        labels = torch.tensor([f.action for f in frames], device=scores.device)
        cue = torch.tensor([f.cue for f in frames], device=scores.device)
        eligible = torch.tensor([f.eligible for f in frames], device=scores.device, dtype=torch.float32)
        base = F.cross_entropy(scores, labels, reduction="none")
        neutral = -scores.log_softmax(-1)[:, :2].mean(-1)
        admit = F.binary_cross_entropy_with_logits(gate, eligible, reduction="none")
        actual = F.cross_entropy(Policy.adjusted(scores, slope, cue), labels.clamp_max(1), reduction="none")
        return torch.where(eligible.bool(), neutral + actual, base) + admit


class Branch(nn.Module):
    def __init__(self, plan, planned):
        super().__init__()
        cfg = plan["adaptation"]
        self.layers = tuple(cfg["layers"])
        self.target = cfg["target"]
        self.scale = cfg["alpha"] / cfg["rank"]
        count, rank = len(self.layers), cfg["rank"]
        rng = torch.Generator().manual_seed(plan["training"]["seed"])
        bound = 1 / math.sqrt(cfg["input"])
        self.left = nn.Parameter(torch.empty(count, rank, cfg["input"]).uniform_(-bound, bound, generator=rng))
        self.right = nn.Parameter(torch.zeros(count, cfg["output"], rank))
        self.gain = nn.Parameter(torch.zeros(count, len(MOVES), rank)) if planned else None
        self.policy = Policy(cfg["output"]) if planned else None

    def projections(self, lm):
        modules = [lm.model.layers[i].get_submodule(self.target) for i in self.layers]
        check(len(set(modules)) == len(self.layers) and all(
            isinstance(m, nn.Linear) and m.in_features == self.left.size(2)
            and m.out_features == self.right.size(1) for m in modules), "layout")
        return modules

    def corrections(self, action, enabled):
        if self.gain is None or action is None:
            return None
        x = self.gain.tanh()
        gains = x - x.mean(1, keepdim=True)
        return 1 + gains.index_select(1, action) * enabled[None, :, None]

    @contextmanager
    def connected(self, lm, starts=None, action=None, enabled=None):
        check(not getattr(lm, "_verbs_active", False), "nested_adapters")
        gains = self.corrections(action, enabled)

        def hook(i):
            def apply(module, args, output):
                x = args[0]
                check(x.ndim == 3, "projection_shape")
                z = F.linear(x, self.left[i].to(dtype=x.dtype))
                if gains is not None:
                    z = z * gains[i, :, None, :].to(dtype=z.dtype)
                delta = F.linear(z, self.right[i].to(dtype=x.dtype)) * self.scale
                if starts is not None:
                    positions = torch.arange(x.shape[1], device=x.device)
                    delta = delta * (positions[None, :, None] >= starts[:, None, None])
                return output + delta.to(dtype=output.dtype)
            return apply

        with ExitStack() as stack:
            lm._verbs_active = True
            stack.callback(delattr, lm, "_verbs_active")
            for i, module in enumerate(self.projections(lm)):
                stack.callback(module.register_forward_hook(hook(i)).remove)
            yield self

    def optimizer(self, plan):
        cfg = plan["training"]
        groups = [{"params": [self.left, self.right], "lr": cfg["adapter_lr"]}]
        if self.policy is not None:
            groups.extend([{"params": self.policy.parameters(), "lr": cfg["policy_lr"]},
                           {"params": [self.gain], "lr": cfg["gain_lr"]}])
        return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"], foreach=False)


def teach(lm, branch, frames, enabled, verbs, pad, chunk):
    device = branch.left.device
    planned = branch.policy is not None
    ids = []
    for frame in frames:
        check(frame.target and frame.action >= 0 and frame.eligible >= 0, "training_labels")
        private = (verbs[frame.action],) if planned else ()
        ids.append(torch.tensor(frame.prompt + private + frame.target[:-1], device=device))
    batch = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad)
    offsets = [len(f.prompt) - int(not planned) for f in frames]
    starts = torch.tensor(offsets, device=device)
    action = torch.tensor([f.action for f in frames], device=device)
    flags = torch.tensor(enabled, device=device)
    with branch.connected(lm, starts, action, flags):
        hidden = lm.model(input_ids=batch, use_cache=False).last_hidden_state
    predictors = torch.cat([h[start:start + len(f.target)] for h, start, f in zip(hidden, offsets, frames, strict=True)])
    labels = torch.tensor([i for f in frames for i in f.target], device=device)
    costs = torch.cat([F.cross_entropy(lm.get_output_embeddings()(x).float(), y, reduction="none")
                       for x, y in zip(predictors.split(chunk), labels.split(chunk), strict=True)])
    utterance = torch.stack([v.mean() for v in costs.split([len(f.target) for f in frames])])
    if planned:
        decision = branch.policy.loss(*branch.policy(lm, hidden, frames, verbs), frames)
    else:
        decision = torch.zeros_like(utterance)
    return utterance, decision


def step(lm, branch, optimizer, records, verbs, pad, cfg):
    optimizer.zero_grad(set_to_none=True)
    loss = torch.zeros(2, device=branch.left.device)
    for start in range(0, len(records), cfg["micro"]):
        frames, flags = zip(*records[start:start + cfg["micro"]], strict=True)
        spoken, selection = teach(lm, branch, frames, flags, verbs, pad, cfg["vocab_chunk"])
        value = torch.stack((spoken.sum(), selection.sum())) / len(records)
        check(bool(torch.isfinite(value).all()), "nonfinite_loss")
        value.sum().backward()
        loss += value.detach()
    torch.nn.utils.clip_grad_norm_(branch.parameters(), cfg["clip"], error_if_nonfinite=True)
    optimizer.step()
    return loss


def fit(lm, branch, frames, verbs, pad, plan, guard, report):
    cfg = plan["training"]
    optimizer = branch.optimizer(plan)
    report.update(steps=0, losses=[])
    for epoch in schedule(frames, cfg["seed"]):
        totals = torch.zeros(2, device=branch.left.device)
        for start in range(0, len(epoch), cfg["batch"]):
            guard()
            records = [(frames[i], flag) for i, flag in epoch[start:start + cfg["batch"]]]
            totals += step(lm, branch, optimizer, records, verbs, pad, cfg)
            report["steps"] += 1
        report["losses"].append((totals / (len(epoch) // cfg["batch"])).tolist())
        check(not any(p.grad is not None for p in lm.parameters()), "base_grad")
        check(all(bool(torch.isfinite(p).all()) for p in branch.parameters()), "fit_finite")
        check(bool(branch.right.abs().sum((1, 2)).gt(0).all()), "unused_layer")
        if branch.policy is not None:
            check(bool(branch.gain.abs().sum((1, 2)).gt(0).all()), "unused_gain")
    check(report["steps"] == cfg["steps_per_fit"], "step_count")
    optimizer.zero_grad(set_to_none=True)
    branch.eval()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def condition(branch, lm, hidden, frames, verbs, mode):
    x, gate, slope = branch.policy(lm, hidden, frames, verbs)
    check(all(bool(torch.isfinite(t).all()) for t in (x, gate, slope)), "nonfinite_policy")
    cue = torch.tensor([f.cue for f in frames], device=x.device)
    chosen = Policy.choose(x, gate, slope, cue if mode != "mute" else cue * 0)
    flip = torch.tensor(FLIP, device=x.device)
    if mode in ("oracle", "opposite"):
        check(all(f.action >= 0 for f in frames), "no_oracle")
        chosen = torch.tensor([f.action for f in frames], device=x.device)
        if mode == "opposite":
            chosen = flip[chosen]
    route = flip[chosen] if mode == "permute" else chosen
    enabled = torch.full_like(chosen, int(mode != "B"))
    return chosen, route, enabled, gate >= 0


@torch.inference_mode()
def decode(lm, branch, frames, verbs, stops, mode, limit, guard, *, cached=True, trace=False, clock=None):
    import time

    check(mode in ("A", "B", "C", "oracle", "opposite", "mute", "permute"), "arm")
    planned = branch.policy is not None
    check(planned == (mode != "A") and len({len(f.prompt) for f in frames}) == 1, "decode_layout")
    device = branch.left.device
    guard()
    synchronize(device)
    began = time.monotonic()
    prefix = torch.tensor([f.prompt for f in frames], device=device)
    starts = torch.full((len(frames),), prefix.size(1) - int(not planned), device=device)
    choice, route, enabled, eligible = None, None, None, None
    if planned:
        decision = lm.model(input_ids=prefix, use_cache=cached)
        choice, route, enabled, eligible = condition(branch, lm, decision.last_hidden_state, frames, verbs, mode)
        marker = torch.tensor(verbs, device=device)[choice][:, None]
        if cached:
            check(decision.cache is not None, "missing_cache")
            with branch.connected(lm, action=route, enabled=enabled):
                result = lm.model(input_ids=marker, cache=decision.cache, use_cache=True)
        else:
            prefix = torch.cat((prefix, marker), dim=1)
            with branch.connected(lm, starts, route, enabled):
                result = lm.model(input_ids=prefix, use_cache=False)
    else:
        with branch.connected(lm, starts):
            result = lm.model(input_ids=prefix, use_cache=cached)
    sequences = [[] for _ in frames]
    traces = []
    first = None
    with branch.connected(lm, None if cached else starts, route, enabled):
        for index in range(limit):
            logits = lm.get_output_embeddings()(result.last_hidden_state[:, -1])
            check(bool(torch.isfinite(logits).all()), "nonfinite_logits")
            tokens = logits.argmax(-1)
            values = tokens.tolist()
            if index == 0:
                first = time.monotonic()
            if trace:
                traces.append(logits.float().cpu())
            for seq, token in zip(sequences, values, strict=True):
                if not seq or seq[-1] not in stops:
                    seq.append(token)
            if index + 1 == limit or all(seq[-1] in stops for seq in sequences):
                break
            guard()
            if cached:
                check(result.cache is not None, "missing_cache")
                result = lm.model(input_ids=tokens[:, None], use_cache=True, cache=result.cache)
            else:
                prefix = torch.cat((prefix, tokens[:, None]), dim=1)
                result = lm.model(input_ids=prefix, use_cache=False)
    synchronize(device)
    elapsed = time.monotonic() - began
    if clock is not None:
        clock.update(first_ms=(first - began) * 1000, total_ms=elapsed * 1000)
    actions = choice.tolist() if planned else [None] * len(frames)
    gates = eligible.tolist() if planned else [None] * len(frames)
    return sequences, actions, gates, traces


def compare_cache(lm, branch, frame, verbs, stops, mode, guard):
    args = lm, branch, [frame], verbs, stops, mode, 4, guard
    left = decode(*args, trace=True)
    right = decode(*args, cached=False, trace=True)
    again = decode(*args)
    check(left[:3] == right[:3] == again[:3], "cache_parity")
    diff = max((a - b).abs().max().item() for a, b in zip(left[3], right[3], strict=True))
    return {"tokens": len(left[0][0]), "greedy_exact": True, "max_logit_drift": diff}


def row_output(tokenizer, frame, mode, sequence, action, stops):
    ended = sequence[-1] in stops
    spoken = sequence[:-1] if ended else sequence
    text = tokenizer.decode(spoken, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return {"id": frame.ident, "arm": mode, "reply": text, "end": "eos" if ended else "limit",
            "truncated": not ended, "tokens": len(sequence), "verb": MOVES[action] if action is not None else None}

import math

import torch
from torch.nn import functional as F

from inkling_duplex.tone_attention import ToneAttention


ARMS = ("context", "shuffled", "shared")
STOP_WEIGHT = 0.10


def _quartet(batch, index, vocab, pad, stops):
    if set(batch) != {"prompts", "targets", "shuffled"} or any(
        not isinstance(x, torch.Tensor) or x.dtype != torch.long for x in batch.values()
    ):
        raise ValueError("Expected the three integer training tables")
    prompts, targets, shuffled = batch["prompts"], batch["targets"], batch["shuffled"]
    if (
        prompts.ndim != 2
        or targets.ndim != 3
        or targets.shape[:2] != (len(prompts), 4)
        or shuffled.shape != (len(prompts), 4)
        or type(index) is not int
        or not 0 <= index < len(prompts)
    ):
        raise ValueError("Expected a valid training query and four aligned rows")
    prompt, answers, order = (table[index].cpu() for table in (prompts, targets, shuffled))
    if not torch.equal(order.sort().values, torch.arange(4)):
        raise ValueError("Invalid per-query code permutation")
    for table in (prompt, answers):
        if (
            not table.numel()
            or table.min() < -1
            or table.max() >= vocab
            or (table[..., 0] < 0).any()
            or ((table[..., :-1] < 0) & (table[..., 1:] >= 0)).any()
        ):
            raise ValueError("Expected nonempty vocabulary IDs with -1 suffixes")
    lengths = (answers >= 0).sum(1)
    if (
        lengths.min() < 2
        or (answers.gather(1, lengths[:, None] - 1) != stops[0]).any()
        or (answers == stops[0]).sum() != 4
        or (answers == stops[1]).any()
    ):
        raise ValueError("Every reply needs ordinary tokens and one true terminal token")
    prefix = prompt[prompt >= 0]
    targets = answers[:, : int(lengths.max())]
    previous = targets[:, :-1]
    previous = previous.masked_fill((previous < 0) | (previous == stops[0]), pad)
    x = torch.cat((prefix.expand(4, -1), previous), dim=1)
    labels = F.pad(targets.masked_fill(targets < 0, -100), (len(prefix) - 1, 0), value=-100)
    return x, labels, order


def _backward(head, hidden, labels, stop, chunk):
    if (
        hidden.shape != (*labels.shape, head.weight.shape[1])
        or hidden.dtype != torch.float16
        or not hidden.requires_grad
    ):
        raise ValueError("Expected aligned FP16 decoder states with a gradient path")
    active = labels != -100
    lengths = active.sum(1)
    states = hidden[active]
    gold = labels[active]
    last = gold == stop
    normalizer = lengths.float().reciprocal()[:, None].expand_as(labels)[active]
    weights = (normalizer + STOP_WEIGHT * last) / 4
    gradients = torch.empty_like(states)
    terms = torch.empty_like(weights)
    for start in range(0, len(gold), chunk):
        section = slice(start, start + chunk)
        part = states[section].detach().requires_grad_(True)
        nll = F.cross_entropy(head(part).float(), gold[section], reduction="none")
        gradients[section] = torch.autograd.grad(nll, part, grad_outputs=weights[section])[0]
        terms[section] = nll.detach()
    states.backward(gradients)
    row_nll, stop_nll, ordinary_nll, token_nll = torch.stack(
        (
            (terms * normalizer).sum() / 4,
            terms.masked_fill(~last, 0).sum() / 4,
            terms.masked_fill(last, 0).sum() / (len(gold) - 4),
            terms.mean(),
        )
    ).tolist()
    if not math.isfinite(token_nll):
        raise ValueError("Nonfinite full-vocabulary training loss")
    return {
        "rows": 4,
        "tokens": len(gold),
        "ordinary": len(gold) - 4,
        "stops": 4,
        "nll": row_nll,
        "token_nll": token_nll,
        "ordinary_nll": ordinary_nll,
        "stop_nll": stop_nll,
        "loss": row_nll + STOP_WEIGHT * stop_nll,
    }


class AttentionTrainer:
    def __init__(self, lm, *, arm, seed, lr, weight_decay, clip, pad, stops, chunk=64):
        self.lm = lm
        self.head = lm.get_output_embeddings()
        weight = lm.get_input_embeddings().weight
        if (
            self.head.weight is not weight
            or getattr(self.head, "bias", None) is not None
            or weight.dtype != torch.float16
            or weight.ndim != 2
        ):
            raise ValueError("Expected a tied FP16 decoder without output bias")
        self.vocab, self.device = len(weight), weight.device
        if (
            arm not in ARMS
            or type(chunk) is not int
            or not 1 <= chunk <= 64
            or not isinstance(stops, (list, tuple))
            or len(stops) != 2
            or any(type(i) is not int or not 0 <= i < self.vocab for i in (pad, *stops))
            or stops[0] == stops[1]
            or any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in (lr, weight_decay, clip)
            )
            or min(lr, clip) <= 0
            or weight_decay < 0
        ):
            raise ValueError("Invalid arm, vocabulary IDs, chunk or optimizer settings")
        self.arm, self.pad, self.stops = arm, pad, tuple(stops)
        self.clip, self.chunk = clip, chunk
        self.adapter = ToneAttention(lm, seed=seed).to(self.device)
        if arm == "shared":
            for projection in self.adapter.projections.values():
                projection.G.requires_grad_(False)
        self.parameters = [p for p in self.adapter.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=lr, weight_decay=weight_decay)
        self._initial = self.state()
        self._orders = {}
        self._history = []

    def step(self, batch, index):
        if isinstance(index, torch.Tensor) and index.ndim == 0 and index.dtype == torch.long:
            index = int(index)
        x, labels, order = _quartet(batch, index, self.vocab, self.pad, self.stops)
        if index in self._orders and not torch.equal(self._orders[index], order):
            raise ValueError("Training code permutation changed between visits")
        codes = order if self.arm == "shuffled" else torch.arange(4)
        x, labels = x.to(self.device), labels.to(self.device)
        mask = torch.zeros_like(x, dtype=torch.bool) if self.arm == "shared" else None
        view = self.adapter.bind(self.lm, codes.to(self.device), mask)
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, enabled=False):
            embeds = self.lm.get_input_embeddings()(x)
            hidden = view.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
            stats = _backward(self.head, hidden, labels, self.stops[0], self.chunk)
        if any(p.grad is None for p in self.parameters):
            raise ValueError("Disconnected attention adapter")
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.clip, error_if_nonfinite=True)
        self.optimizer.step()
        self.adapter.validate()
        stats.update(step=len(self._history) + 1, grad_norm=float(norm))
        self._orders[index] = order.clone()
        self._history.append(stats)
        return stats.copy()

    def state(self):
        return {k: v.to("cpu", copy=True) for k, v in self.adapter.state_dict().items()}

    def reload(self, state):
        current = self.state()
        if state.keys() != current.keys() or any(
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.float32
            or not torch.equal(t.cpu(), current[k])
            for k, t in state.items()
        ):
            raise ValueError("Adapter checkpoint differs from the trained weights")
        restored = ToneAttention(self.lm)
        restored.load_state_dict(state, strict=True)
        restored.validate()
        return restored.to(self.device).eval().requires_grad_(False)

    def report(self):
        rows = self._history
        if not rows:
            raise ValueError("No training steps")
        counts = {k: sum(r[k] for r in rows) for k in ("rows", "tokens", "ordinary", "stops")}
        means = {
            k: math.fsum(r[k] for r in rows) / len(rows)
            for k in ("loss", "nll", "stop_nll", "grad_norm")
        }
        for k, n in (("token_nll", "tokens"), ("ordinary_nll", "ordinary")):
            means[k] = math.fsum(r[k] * r[n] for r in rows) / counts[n]
        movement = dict.fromkeys(("A", "B", "G"), 0.0)
        for k, value in self.state().items():
            change = value.double() - self._initial[k]
            movement[k.rsplit(".", 1)[1]] += float(change.square().sum())
        movement["total"] = sum(movement.values())
        return counts | means | {
            "steps": len(rows),
            "queries": len(self._orders),
            "peak_grad": max(r["grad_norm"] for r in rows),
            "movement": {k: math.sqrt(v) for k, v in movement.items()},
        }

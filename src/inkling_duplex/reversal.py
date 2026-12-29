from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from inkling_duplex.reply_lora import LowRank
from inkling_duplex.tone_attention import _view


STOPS = (248046, 248044)
BETA = 0.1
_RANK = 4
_BLOCKS = (22, 23)


def _tied_head(lm):
    head = lm.get_output_embeddings()
    if (
        not isinstance(head, nn.Linear)
        or head.weight is not lm.get_input_embeddings().weight
        or head.bias is not None
        or head.weight.requires_grad
        or head.weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or lm.training
    ):
        raise ValueError("Expected a frozen tied vocabulary projection in evaluation mode")
    return head


def _targets(lm):
    layers = getattr(getattr(lm, "model", None), "layers", None)
    if (
        not isinstance(layers, nn.ModuleList)
        or len(layers) != 24
        or any(m.training for m in lm.modules())
        or any(p.requires_grad for p in lm.parameters())
    ):
        raise ValueError("Expected a frozen 24-block decoder in evaluation mode")
    weight = _tied_head(lm).weight
    result = {}
    for i in _BLOCKS:
        down = getattr(getattr(layers[i], "mlp", None), "down_proj", None)
        if (
            not isinstance(down, nn.Linear)
            or down.out_features != weight.shape[1]
            or down.weight.device != weight.device
            or down.weight.dtype != weight.dtype
            or down.weight is weight
        ):
            raise ValueError(f"Incompatible MLP down projection at block {i}")
        result[str(i)] = down
    if result["22"].weight is result["23"].weight:
        raise ValueError("Expected independent down projections")
    return result


class _DownProjection(nn.Module):
    def __init__(self, base, branch):
        super().__init__()
        self.base = base
        self.branch = branch
        self.training = base.training

    def forward(self, x):
        base = self.base(x)
        with torch.autocast(x.device.type, enabled=False):
            return (base.float() + self.branch(x.float())).to(base.dtype)


class Reversal(nn.Module):
    def __init__(self, lm, *, seed):
        super().__init__()
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Expected an unsigned 64-bit seed")
        rng = torch.Generator(device="cpu").manual_seed(seed)
        self.branches = nn.ModuleDict()
        for name, base in _targets(lm).items():
            with torch.device("cpu"):
                branch = LowRank(base.in_features, base.out_features, _RANK, _RANK, rng)
            self.branches[name] = branch.to(base.weight.device)

    def bind(self, lm, *, enabled=True):
        if type(enabled) is not bool:
            raise ValueError("Expected a boolean enable flag")
        if not enabled:
            return lm
        replacements = {}
        bounds = []
        for name, base in _targets(lm).items():
            branch = self.branches[name]
            if (
                branch.a.shape != (_RANK, base.in_features)
                or branch.b.shape != (base.out_features, _RANK)
                or any(
                    p.device != base.weight.device or p.dtype != torch.float32
                    for p in branch.parameters()
                )
            ):
                raise ValueError("Expected matching FP32 adapter projections")
            bounds.extend(p.detach().abs().amax() for p in branch.parameters())
            block = lm.model.layers[int(name)]
            mlp = _view(block.mlp, {"down_proj": _DownProjection(base, branch)})
            replacements[name] = _view(block, {"mlp": mlp})
        if not torch.isfinite(torch.stack(bounds)).all():
            raise ValueError("Nonfinite adapter weights")
        layers = _view(lm.model.layers, replacements)
        return _view(lm, {"model": _view(lm.model, {"layers": layers})})

    def export(self):
        return {key: p.detach().to("cpu", copy=True) for key, p in self.state_dict().items()}

    @classmethod
    def restore(cls, lm, state):
        layer = cls(lm, seed=0)
        expected = layer.state_dict()
        if not isinstance(state, dict) or state.keys() != expected.keys() or any(
            not isinstance(p, torch.Tensor)
            or p.shape != expected[key].shape
            or p.dtype != torch.float32
            or p.layout != torch.strided
            or p.is_meta
            or not torch.isfinite(p).all()
            for key, p in state.items()
        ):
            raise ValueError("Invalid reversal adapter checkpoint")
        layer.load_state_dict(state, strict=True)
        return layer


@dataclass(frozen=True, slots=True)
class Scores:
    prompt: torch.Tensor
    replies: torch.Tensor
    token_logp: torch.Tensor

    @property
    def mask(self):
        return self.replies >= 0

    @property
    def logp(self):
        return self.token_logp.masked_fill(~self.mask, 0).sum(1)

    @property
    def ce(self):
        return -self.logp[0] / self.mask[0].sum()


def _trim(ids, ndim, vocab):
    if (
        not isinstance(ids, torch.Tensor)
        or ids.dtype != torch.long
        or ids.ndim != ndim
        or not ids.numel()
        or (ndim == 2 and len(ids) not in (1, 2))
    ):
        raise ValueError("Expected one shared prompt and one or two reply rows")
    ids = ids.detach().to("cpu", copy=True)
    if (
        ids.min() < -1
        or ids.max() >= vocab
        or (ids[..., 0] < 0).any()
        or ((ids[..., :-1] < 0) & (ids[..., 1:] >= 0)).any()
    ):
        raise ValueError("Expected vocabulary IDs with optional -1 suffixes")
    return ids[..., : int((ids >= 0).sum(-1).max())]


def _logp(head, states, labels):
    return -F.cross_entropy(head(states).float(), labels, reduction="none")


def score(lm, prompt, replies, *, stops=STOPS, chunk=64):
    head = _tied_head(lm)
    vocab, device = len(head.weight), head.weight.device
    if (
        type(chunk) is not int
        or not 1 <= chunk <= 64
        or not isinstance(stops, (list, tuple))
        or len(stops) != 2
        or any(type(i) is not int or not 0 <= i < vocab for i in stops)
        or stops[0] == stops[1]
    ):
        raise ValueError("Invalid projection chunk or stop pair")
    eos, pad = stops
    prompt = _trim(prompt, 1, vocab)
    replies = _trim(replies, 2, vocab)
    lengths = (replies >= 0).sum(1)
    if (
        lengths.min() < 2
        or (replies.gather(1, lengths[:, None] - 1) != eos).any()
        or ((replies == eos).sum(1) != 1).any()
        or (replies == pad).any()
    ):
        raise ValueError("Expected nonempty replies ending in exactly one assistant EOS")
    prompt, replies = prompt.to(device), replies.to(device)
    mask = replies >= 0
    previous = replies[:, :-1]
    previous = previous.masked_fill((previous == eos) | (previous < 0), pad)
    ids = torch.cat((prompt.expand(len(replies), -1), previous), 1)
    with torch.autocast(device.type, enabled=False):
        embeds = lm.get_input_embeddings()(ids)
        hidden = lm.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
        states = hidden[:, len(prompt) - 1 :][mask]
        terms = []
        for h, y in zip(states.split(chunk), replies[mask].split(chunk), strict=True):
            if h.requires_grad:
                term = checkpoint(_logp, head, h, y, use_reentrant=False, preserve_rng_state=False)
            else:
                term = _logp(head, h, y)
            terms.append(term)
    values = torch.cat(terms)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite assistant log probability")
    return Scores(prompt, replies, values.new_zeros(replies.shape).masked_scatter(mask, values))


def dpo(policy: Scores, reference: Scores):
    if (
        len(policy.replies) != 2
        or torch.equal(policy.replies[0], policy.replies[1])
        or reference.token_logp.requires_grad
        or policy.token_logp.device != reference.token_logp.device
        or not torch.equal(policy.prompt, reference.prompt)
        or not torch.equal(policy.replies, reference.replies)
        or any(
            s.token_logp.shape != s.replies.shape
            or s.token_logp.dtype != torch.float32
            or not torch.isfinite(s.token_logp).all()
            for s in (policy, reference)
        )
    ):
        raise ValueError("Expected an aligned, distinct preference pair and frozen CE reference")
    gain = policy.logp - reference.logp
    return -F.logsigmoid(BETA * (gain[0] - gain[1]))

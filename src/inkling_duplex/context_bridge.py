import torch
from torch import nn

from .qwen_audio_bridge import inject_soft_audio_embeddings
from .timed_bridge import TimedBridge, validate_mask

ANCHOR = 320
VIEW = 192
CONTEXT = 5 * VIEW
WIDTH = ANCHOR + CONTEXT + 4
HIDDEN = 64
SCALE = 0.5


def layout(slots):
    if slots.ndim != 3 or slots.size(-1) != WIDTH or slots.dtype != torch.float32:
        raise ValueError("Expected a five-view context and the original four clock values")
    return validate_mask(slots)


def variant(slots, name):
    layout(slots)
    if name in ("wide", "uniform", "random"):
        return slots
    values = slots.clone()
    first = slots[..., ANCHOR : ANCHOR + VIEW]
    if name == "speech":
        values[..., ANCHOR + VIEW : ANCHOR + 2 * VIEW] = first
    elif name == "anchor":
        values[..., ANCHOR:-4] = first.repeat(1, 1, 5)
    elif name == "timing":
        values[..., ANCHOR:-4] = slots[..., -4:].repeat(1, 1, CONTEXT // 4)
    else:
        raise ValueError("Unregistered context treatment")
    return values


def exchange_context(slots, donors):
    mask = layout(slots)
    if (
        donors.shape != (slots.size(0),)
        or donors.dtype != torch.long
        or donors.device != slots.device
        or not torch.equal(donors.sort().values, torch.arange(len(slots), device=slots.device))
    ):
        raise ValueError("Expected a permutation of recording indices")
    size = mask.sum(1, keepdim=True)
    tick = torch.arange(slots.size(1), device=slots.device).view(1, -1)
    index = (2 * tick + 1) * size[donors] // (2 * size)
    assigned = slots[donors[:, None], index.masked_fill(~mask, 0), ANCHOR:-4]
    result = slots.clone()
    result[..., ANCHOR:-4] = assigned.masked_fill(~mask.unsqueeze(-1), 0)
    return result


class Correction(nn.Module):
    def __init__(self, anchor):
        super().__init__()
        if (
            not isinstance(anchor, TimedBridge)
            or anchor.cfg.width != ANCHOR + 4
            or anchor.cfg.slots != 1
        ):
            raise ValueError("Expected a frozen 320-channel timed speech bridge")
        self.anchor = anchor.requires_grad_(False).eval()
        self.register_buffer("center", torch.zeros(CONTEXT))
        self.register_buffer("scale", torch.ones(CONTEXT))
        self.adjust = nn.Sequential(
            nn.Linear(CONTEXT, HIDDEN),
            nn.GELU(),
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, anchor.cfg.embedding, bias=False),
            nn.Tanh(),
        )
        nn.init.zeros_(self.adjust[-2].weight)

    @classmethod
    def create(cls, anchor, training):
        mask = layout(training)
        values = training[mask][:, ANCHOR:-4].detach()
        model = cls(anchor).to(anchor.center.device)
        sigma, mean = torch.std_mean(values, dim=0, correction=0)
        model.center.copy_(mean)
        model.scale.copy_(sigma.clamp_min(1e-5))
        return model

    def train(self, mode=True):
        super().train(mode)
        self.anchor.eval()
        return self

    def forward(self, slots, zero=False):
        mask = layout(slots)
        reference = self.anchor(torch.cat((slots[..., :ANCHOR], slots[..., -4:]), dim=-1))
        if zero:
            return reference
        normalized = (slots[mask][:, ANCHOR:-4] - self.center) / self.scale
        scale = reference[mask].square().mean(-1, keepdim=True).sqrt() * SCALE
        result = reference.clone()
        result[mask] = reference[mask] + scale * self.adjust(normalized)
        return result

    def inject(self, ids, embeddings, slots, zero=False):
        soft = self(slots, zero=zero)
        return inject_soft_audio_embeddings(
            ids, embeddings, soft, slots[..., -3] > 0, audio_pad_id=self.anchor.cfg.pad
        )

    def export(self):
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if not k.startswith("anchor.")
        }

    @classmethod
    def restore(cls, anchor, weights):
        model = cls(anchor)
        expected = model.export()
        if (
            set(weights) != set(expected)
            or any(
                not isinstance(v, torch.Tensor)
                or v.shape != expected[k].shape
                or v.dtype != expected[k].dtype
                or not torch.isfinite(v).all()
                for k, v in weights.items()
            )
            or torch.any(weights["scale"] < 1e-5)
        ):
            raise ValueError("Invalid context correction weights")
        model.load_state_dict(model.state_dict() | weights, strict=True)
        return model.to(anchor.center.device).eval()

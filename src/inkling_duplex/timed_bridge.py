import torch

from .qwen_audio_bridge import inject_soft_audio_embeddings
from .utterance_bridge import UtteranceBridge


def validate_mask(chunks):
    if (
        chunks.ndim != 3
        or chunks.size(-1) <= 4
        or not chunks.numel()
        or not torch.is_floating_point(chunks)
        or not torch.isfinite(chunks).all()
    ):
        raise ValueError("Expected finite timed audio features")
    elapsed, duration = chunks[..., -4], chunks[..., -3]
    valid = duration > 0
    if (
        not valid[:, 0].all()
        or torch.any(valid[:, 1:] & ~valid[:, :-1])
        or torch.any(chunks[~valid] != 0)
        or not torch.allclose(elapsed, duration.cumsum(1).masked_fill(~valid, 0), atol=1e-5)
    ):
        raise ValueError("Expected contiguous chunks with a cumulative clock and zero padding")
    return valid


class TimedBridge(UtteranceBridge):
    @classmethod
    def from_chunks(cls, cfg, training, rms):
        return cls.create(cfg, training[validate_mask(training)].unsqueeze(1), None, rms)

    def forward(self, slots, zero=False):
        valid = validate_mask(slots)
        projected = super().forward(slots[valid].unsqueeze(1), zero=zero)
        padded = projected.new_zeros((*valid.shape, self.cfg.embedding))
        padded[valid] = projected[:, 0]
        return padded

    def inject(self, ids, embeddings, slots, zero=False):
        soft = self(slots, zero=zero)
        return inject_soft_audio_embeddings(
            ids, embeddings, soft, slots[..., -3] > 0, audio_pad_id=self.cfg.pad
        )

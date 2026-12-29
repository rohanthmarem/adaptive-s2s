from __future__ import annotations

import torch

from .affect_tokens import AFFECTS, SLOTS, AffectTokens

ARMS = ("action", "rotated", "vocabulary", "gaussian", "exchange")
VARIANTS = 3
LIMIT = 16
VOCAB = 240000
SHAPE = (len(AFFECTS), VARIANTS, SLOTS)


def tokens(groups, encode, seed, vocab=VOCAB):
    if (
        type(vocab) is not int
        or not 1 <= vocab <= VOCAB
        or len(groups) != len(AFFECTS)
        or any(len(group) != VARIANTS for group in groups)
    ):
        raise ValueError("Invalid response prior or vocabulary")
    used = set()
    rows = []
    for group in groups:
        for words in group:
            if (
                len(words) != SLOTS
                or words[-1] != "."
                or tuple(words) in used
                or any(not word.isascii() or not word.isalpha() for word in words[:-1])
            ):
                raise ValueError("Expected distinct aligned action paraphrases")
            used.add(tuple(words))
            for word in words:
                ids = encode((" " if word != "." else "") + word)
                if not 1 <= len(ids) <= LIMIT or any(
                    type(i) is not int or not 0 <= i < vocab for i in ids
                ):
                    raise ValueError("Invalid action token")
                rows.append(torch.tensor(ids, dtype=torch.long))
    words = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-1).view(
        *SHAPE, -1
    )
    available = torch.ones(vocab, dtype=torch.bool)
    valid = words >= 0
    available[words[valid]] = False
    choices = torch.where(available)[0]
    if not len(choices):
        raise ValueError("No comparison vocabulary")
    other = torch.full_like(words, -1)
    rng = torch.Generator().manual_seed(seed)
    other[valid] = choices[torch.randint(len(choices), words[valid].shape, generator=rng)]
    return torch.stack([words, other])


def verify(bank, vocab):
    if (
        bank.ndim != 5
        or bank.shape[:4] != (2, *SHAPE)
        or bank.dtype != torch.long
        or not 1 <= bank.shape[-1] <= LIMIT
        or bank.min() < -1
        or bank.max() >= vocab
    ):
        raise ValueError("Unexpected action table shape or range")
    valid = bank >= 0
    if (
        not valid[..., 0].all()
        or not torch.equal(valid[0], valid[1])
        or (valid[..., 1:] & ~valid[..., :-1]).any()
        or torch.isin(bank[0][valid[0]], bank[1][valid[1]]).any()
    ):
        raise ValueError("Incomplete or overlapping initialization groups")


@torch.no_grad()
def table(weight, bank, arm, rotate, seed):
    if (
        weight.ndim != 2
        or not weight.is_floating_point()
        or not weight.numel()
        or arm not in ARMS
        or sorted(rotate) != list(range(len(AFFECTS)))
        or any(i == j for i, j in enumerate(rotate))
    ):
        raise ValueError("Unexpected embedding shape, experiment or derangement")
    verify(bank, len(weight))
    rms = float(weight[:4096].detach().float().square().mean().sqrt())
    if arm == "gaussian":
        codes = torch.randn(
            len(AFFECTS), SLOTS, weight.shape[1], generator=torch.Generator().manual_seed(seed)
        )
    else:
        ids = bank[int(arm == "vocabulary")].to(weight.device)
        words = weight[ids.clamp_min(0)].float()
        mask = ids.unsqueeze(-1) >= 0
        codes = (words.masked_fill(~mask, 0.0).sum(-2) / mask.sum(-2)).mean(1)
        if arm == "rotated":
            codes = codes[rotate]
    scale = codes.square().mean(-1, keepdim=True).sqrt()
    if not torch.isfinite(scale).all() or (scale < 1.0e-8).any():
        raise ValueError("Missing response prior")
    record = {"names": AFFECTS, "codes": (codes / scale).cpu(), "rms": rms}
    return AffectTokens.restore(record).to(weight.device)

import torch
from torch import nn

from .delivery_model import DIGITS

CUES = ("laugh", "filler", "inhale", "lengthening", "cutoff", "appeal")


class UnitDecoder(nn.Module):
    def __init__(self, codec=None):
        super().__init__()
        self.codec = codec
        self.read = nn.Sequential(
            nn.Conv1d(DIGITS, 48, 3, padding=1),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Conv1d(48, 48, 3, padding=1),
            nn.SiLU(),
        )
        self.out = nn.Sequential(
            nn.Linear(48 * 3, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, len(CUES))
        )

    def logits(self, z, mask):
        x = z * mask.unsqueeze(-1)
        h = self.read(x.transpose(1, 2)).transpose(1, 2)
        count = mask.sum(1)
        mean = (h * mask.unsqueeze(-1)).sum(1) / count.unsqueeze(-1)
        peak = h.masked_fill(~mask.unsqueeze(-1), -1e4).amax(1)
        end = h[torch.arange(len(mask), device=h.device), count - 1]
        return self.out(torch.cat((mean, peak, end), 1))


def boundaries(words, duration):
    from .conversation_model import TICK, WINDOW

    limit = WINDOW * TICK
    group = []
    for word in words:
        if group and (word["start"] - group[-1]["end"] > 0.35 or word["end"] - group[0]["start"] > limit):
            yield group
            group = []
        if 0 < word["end"] - word["start"] <= limit and word["end"] <= duration:
            group.append(word)
        if group and word["text"].endswith((".", "?", "!", ",", ";")):
            yield group
            group = []
    if group:
        yield group


@torch.inference_mode()
def phrase_scores(model, segments, words, duration, spans=None):
    from .conversation_model import TICK, WINDOW
    from .delivery_model import unpack_codes

    ids = torch.tensor([value for segment in segments for value in segment["ids"]])
    rows = []
    if spans:
        for left, right in spans:
            if not 0 <= left < right <= duration or not 0.24 - 1e-6 <= right - left <= WINDOW * TICK + 1e-6:
                raise ValueError("Expected an in-range span between 0.24 and 5.12 seconds")
            rows.append({"start": left, "end": right, "source": "requested"})
    else:
        for group in boundaries(words, duration):
            start, end = group[0]["start"], group[-1]["end"]
            if end - start >= 0.24 - 1e-6:
                rows.append(
                    {
                        "start": start,
                        "end": end,
                        "source": "asr",
                        "text": " ".join(w["text"] for w in group),
                    }
                )
    for offset in range(0, len(rows), 128):
        batch = rows[offset : offset + 128]
        start = torch.tensor([round(r["start"] / TICK) for r in batch])
        end = torch.tensor([round(r["end"] / TICK) for r in batch])
        positions = start[:, None] + torch.arange(WINDOW)
        mask = (positions < end[:, None]) & (positions < len(ids))
        if not mask.any(1).all():
            raise ValueError("Empty phrase")
        z = unpack_codes(ids[positions.masked_fill(~mask, 0)])
        scores = model.unit_head.logits(z, mask).sigmoid().tolist()
        for row, values in zip(batch, scores, strict=True):
            row["cue_scores"] = {k: round(v, 4) for k, v in zip(CUES, values, strict=True)}
    return rows

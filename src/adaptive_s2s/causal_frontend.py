import torch
from torch import nn
from torch.nn import functional as F


class CausalSpeechStem(nn.Module):
    context = 80
    stride = 320

    def __init__(self, projected: int = 96):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i, (kernel, stride) in enumerate([(10, 5)] + [(3, 2)] * 4 + [(2, 2)] * 2):
            self.convs.append(nn.Conv1d(512 if i else 1, 512, kernel, stride, bias=False))
            self.norms.append(nn.LayerNorm(512))
        self.projection = nn.Linear(512, projected)

    def load_frontend(self, state: dict):
        base = "modality_encoders.AUDIO.local_encoder.conv_layers."
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            key = f"{base}{i}."
            conv.load_state_dict({"weight": state[key + "0.weight"]})
            norm.load_state_dict({k: state[key + "2.1." + k] for k in ("weight", "bias")})

    def features(self, waveform: torch.Tensor, past: torch.Tensor | None = None):
        if waveform.shape[1] < self.stride or waveform.shape[1] % self.stride:
            raise ValueError("Supply complete frames of 320 samples")
        joined = F.pad(waveform, (self.context, 0)) if past is None else torch.cat((past, waveform), 1)
        h = joined[:, None] * 32
        for conv, norm in zip(self.convs, self.norms, strict=True):
            h = F.gelu(norm(conv(h).transpose(1, 2))).transpose(1, 2)
        return h.transpose(1, 2), joined[:, -self.context :].clone()

    def forward(self, waveform: torch.Tensor, past: torch.Tensor | None = None):
        h, state = self.features(waveform, past)
        return self.projection(h).clamp(-4, 4), state

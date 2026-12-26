import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from v6_odyssey_weights import FILES, weights

LABELS = {
    "Categorical": ("angry", "sad", "happy", "surprised", "fearful", "disgusted", "contempt", "neutral"),
    "Multi-Attributes": ("arousal", "dominance", "valence"),
}


def attentive_statistics(hidden, length, scores):
    valid = torch.arange(hidden.shape[1], device=hidden.device)[None] < length[:, None]
    alpha = scores.float().masked_fill(~valid, -torch.inf).softmax(1)[:, :, None]
    x = hidden.float()
    mean = (x * alpha).sum(1)
    std = ((alpha * x.square()).sum(1) - mean.square()).clamp_min(1e-5).sqrt()
    return torch.cat((mean, std), dim=1)


class PodcastTeacher:
    def __init__(self, task, device):
        from transformers import WavLMConfig, WavLMModel

        self.sha = FILES[task][1]
        self.device = device
        all_weights = load_file(weights(task))
        trunk = {name.removeprefix("ssl_model."): p for name, p in all_weights.items() if name.startswith("ssl_model.")}
        self.head = {k: p.to(device) for k, p in all_weights.items() if not k.startswith("ssl_model.")}
        if self.head["ser_model.out.0.bias"].numel() != len(LABELS[task]):
            raise ValueError("Incorrect pretraining target width")
        config = WavLMConfig(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096,
                             feat_extract_norm="layer", do_stable_layer_norm=True, conv_bias=False, num_buckets=320,
                             max_bucket_distance=800)
        with torch.device("meta"):
            model = WavLMModel(config)
        model.load_state_dict(trunk, strict=True, assign=True)
        self.model = model.to(device).eval().requires_grad_(False)

    def project(self, name, x):
        return F.linear(x, self.head[f"{name}.weight"], self.head[f"{name}.bias"])

    @torch.inference_mode()
    def predict(self, waves):
        sizes = np.array([len(wave) for wave in waves])
        if sizes.min() < 400 or sizes.max() > 192000:
            raise ValueError("Expected complete speech segments up to 12 seconds long")
        audio = np.zeros((len(sizes), int(sizes.max())), dtype=np.float32)
        for row, wave in enumerate(waves):
            audio[row, :len(wave)] = (wave + 8.278621631819787e-05) / (0.08485510250851999 + 1e-6)
        counts = torch.from_numpy(sizes).to(self.device)
        mask = torch.arange(audio.shape[1], device=self.device)[None] < counts[:, None]
        frames = self.model(torch.from_numpy(audio).to(self.device), attention_mask=mask.long()).last_hidden_state
        scores = (self.project("pool_model.sap_linear", frames).tanh() @ self.head["pool_model.attention"]).squeeze(-1)
        lengths = self.model._get_feat_extract_output_lengths(counts)
        z = attentive_statistics(frames, lengths, scores)
        h = self.project("ser_model.fc.0.0", z)
        y = F.layer_norm(h, (h.shape[1],), self.head["ser_model.fc.0.1.weight"], self.head["ser_model.fc.0.1.bias"])
        values = self.project("ser_model.out.0", y.relu())
        return values.cpu().numpy(), z.cpu().numpy()

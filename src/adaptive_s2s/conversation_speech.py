import numpy as np
import torch
from torch.nn import functional as F

from .conversation_model import WINDOW
from .delivery_model import SAMPLES, STEPS

ENCODER = "microsoft/wavlm-base-plus"
REVISION = "4c66d4806a428f2e922ccfa1a962776e232d487b"
CHANNELS = 768
LAYERS = (4, 8, 12)


def speech_encoder(device):
    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError("Install the conversation extra to encode WavLM features") from exc

    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    model = AutoModel.from_pretrained(ENCODER, revision=REVISION, dtype=dtype, weights_only=True)
    return model.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def speech_features(encoder, audio, batch=12):
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Expected a finite 16 kHz waveform")
    width = WINDOW * SAMPLES
    result = []
    for start in range(0, len(audio), batch * width):
        chunk = audio[start : start + batch * width]
        waveform = torch.from_numpy(np.asarray(chunk, dtype=np.float32))
        inputs = F.pad(waveform, (0, -len(chunk) % width)).reshape(-1, width)
        inputs = F.pad(inputs, (80, 80)).to(encoder.device, dtype=encoder.dtype)
        output = encoder(inputs, output_hidden_states=True)
        hidden = sum(F.layer_norm(output.hidden_states[i], (CHANNELS,)) for i in LAYERS) / len(LAYERS)
        pooled = hidden.reshape(-1, STEPS, CHANNELS).mean(1)
        count = (len(chunk) + SAMPLES - 1) // SAMPLES
        result.append(pooled[:count].float().cpu().numpy())
    return np.concatenate(result)

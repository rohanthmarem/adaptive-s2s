import hashlib
from pathlib import Path

import numpy as np
import parselmouth
import torch
from torch import nn

RATE = 16000
HOP = 320
STEPS = 4
SAMPLES = HOP * STEPS
BANDS = 32
FEATURES = BANDS + 5
DIGITS = 6
LEVELS = 5
VOCAB = LEVELS**DIGITS
LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "sad")
DEFAULT_MODEL = Path("out/delivery/model.pt")


def mel_bank():
    hz = np.linspace(0, RATE / 2, 513)
    edges = 700 * np.expm1(np.linspace(0, np.log1p(8000 / 700), BANDS + 2))
    lower = (hz[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    upper = (edges[2:] - hz[:, None]) / (edges[2:] - edges[1:-1])
    bank = np.maximum(0, np.minimum(lower, upper))
    return (bank / bank.sum(0)).astype(np.float32)


MEL = mel_bank()


def acoustic_frames(audio):
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite mono audio at 16 kHz")
    count = (len(x) + HOP - 1) // HOP
    padded = np.pad(x, (HOP // 2, count * HOP - len(x) + HOP // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, HOP * 2)[::HOP]
    db = 10 * np.log10(np.maximum(1e-12, np.mean(frames**2, axis=1)))
    spectrum = np.fft.rfft(frames * np.hanning(HOP * 2).astype(np.float32), 1024)
    bands = 10 * np.log10(np.maximum(1e-12, np.abs(spectrum) ** 2 @ MEL))
    f0 = np.zeros(count)
    strength = np.zeros(count)
    if len(x) >= RATE // 10 and db.max() > -70:
        pitch = parselmouth.Sound(x, RATE).to_pitch_ac(
            time_step=HOP / RATE, pitch_floor=65, pitch_ceiling=550
        )
        times = (np.arange(count) + 0.5) * HOP / RATE
        indices = np.rint((times - pitch.x1) / pitch.dx).astype(int)
        valid = (indices >= 0) & (indices < len(pitch.xs()))
        f0[valid] = pitch.selected_array["frequency"][indices[valid]]
        strength[valid] = pitch.selected_array["strength"][indices[valid]]
    voiced = f0 > 0
    pitch_st = 12 * np.log2(np.maximum(1, f0) / 160)
    center = np.median(pitch_st[voiced]) if voiced.any() else 0
    ref = np.percentile(db, 95)
    features = np.column_stack(
        (
            (bands - ref + 5) / 15,
            (db - ref + 12) / 12,
            np.where(voiced, pitch_st / 9, 0),
            np.where(voiced, (pitch_st - center) / 5, 0),
            voiced * 2.0 - 1,
            strength * 2 - 1,
        )
    )
    return features.clip(-4, 4).astype(np.float32), db, f0


def blocks(features):
    padding = -len(features) % STEPS
    frames = np.pad(features, ((0, padding), (0, 0)), mode="edge")
    return frames.reshape(-1, STEPS, FEATURES)


def pack_codes(quantized):
    place = LEVELS ** torch.arange(DIGITS, device=quantized.device)
    return ((quantized * 2).round().long() + 2) @ place


def unpack_codes(ids):
    place = LEVELS ** torch.arange(DIGITS, device=ids.device)
    return ((ids[..., None] // place) % LEVELS - 2).float() / 2


def quantize(latent):
    rounded = (latent * 2).round() / 2
    return latent + (rounded - latent).detach()


class DeliveryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(FEATURES, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU())
        self.project = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, DIGITS), nn.Tanh())

    def encode(self, x, discrete=True):
        frames = self.encoder(x)
        pooled = torch.cat((frames.mean(2), frames.amax(2)), -1)
        latent = self.project(pooled)
        return quantize(latent) if discrete else latent

    @torch.inference_mode()
    def tokenize(self, features):
        batch = torch.from_numpy(blocks(features))[None]
        return pack_codes(self.encode(batch))[0].tolist()


class DeliveryModel(DeliveryEncoder):
    def __init__(self):
        super().__init__()
        self.reconstruct = nn.Sequential(nn.Linear(DIGITS, 48), nn.SiLU(), nn.Linear(48, FEATURES))
        self.context = nn.Sequential(nn.Linear(3 * DIGITS, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU())
        self.classify = nn.Sequential(
            nn.Linear(96, 64), nn.SiLU(), nn.Dropout(0.25), nn.Linear(64, len(LABELS))
        )

    def decode(self, codes, mask):
        masked = codes * mask[..., None]
        adjacent = nn.functional.pad(masked, (0, 0, 1, 1)).unfold(1, 3, 1)
        hidden = self.context(adjacent.flatten(2))
        weights = mask[..., None] / mask.sum(1, keepdim=True)[..., None]
        mean = (hidden * weights).sum(1)
        std = (((hidden - mean[:, None]).square() * weights).sum(1) + 1e-6).sqrt()
        return self.classify(torch.cat((mean, std), -1))

    @torch.inference_mode()
    def predict(self, ids):
        codes = torch.tensor([ids], dtype=torch.long)
        logits = self.decode(unpack_codes(codes), torch.ones_like(codes, dtype=torch.bool))
        return dict(zip(LABELS, logits.softmax(-1)[0].tolist()))


def load_model(path=DEFAULT_MODEL):
    path = Path(path)
    model = DeliveryModel()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval()
    model.fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    return model

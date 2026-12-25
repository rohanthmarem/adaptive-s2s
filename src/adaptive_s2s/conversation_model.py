import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .delivery_model import (
    DIGITS,
    RATE,
    SAMPLES,
    DeliveryEncoder,
    quantize,
    unpack_codes,
)

WINDOW = 64
TICK = SAMPLES / RATE
LABELS = ("laugh", "filler")
DEFAULT_CONVERSATION = Path("out/conversation/wavlm-42/scratch.pt")
JOINT_MODEL = Path("out/conversation/joint/42.pt")


def checkpoint_for(packet):
    if (
        isinstance(packet, dict)
        and JOINT_MODEL.is_file()
        and hashlib.sha256(JOINT_MODEL.read_bytes()).hexdigest() == packet.get("model_sha256")
    ):
        return JOINT_MODEL
    return DEFAULT_CONVERSATION


class ConvBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x):
        return x + self.layers(x)


class SpeechProjection(nn.Module):
    def __init__(self):
        super().__init__()
        from .conversation_speech import CHANNELS

        self.project = nn.Sequential(
            nn.LayerNorm(CHANNELS),
            nn.Linear(CHANNELS, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 48),
            nn.SiLU(),
            nn.Linear(48, DIGITS),
            nn.Tanh(),
        )

    def encode(self, x, discrete=True):
        latent = self.project(x)
        return quantize(latent) if discrete else latent


class ConversationModel(nn.Module):
    def __init__(self, frontend="acoustic", *, joint=False):
        super().__init__()
        if frontend not in ("acoustic", "wavlm"):
            raise ValueError("Unknown conversation frontend")
        self.frontend = frontend
        self.codec = SpeechProjection() if frontend == "wavlm" else DeliveryEncoder()
        self.context = nn.Sequential(
            nn.Conv1d(DIGITS, 64, 1),
            *(ConvBlock(64, dilation) for dilation in (1, 2, 4, 8, 1)),
            nn.Conv1d(64, len(LABELS), 1),
        )

        if joint:
            from .conversation_units import UnitDecoder

            self.unit_head = UnitDecoder()

    def logits(self, codes):
        return self.context(codes.transpose(1, 2)).transpose(1, 2)

    @torch.inference_mode()
    def predict(self, ids):
        codes = unpack_codes(torch.tensor([ids], dtype=torch.long))
        return self.logits(codes)[0].sigmoid().numpy()


def load_conversation(path=DEFAULT_CONVERSATION, *, allow_continuous=False):
    path = Path(path)
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(obj, dict) or not {"frontend", "variant", "thresholds", "weights"} <= obj.keys():
        raise ValueError("Expected a conversation checkpoint")
    if obj["variant"] not in {"scratch", "adapted", "frozen", "joint"} and not (
        allow_continuous and obj["variant"] == "continuous"
    ):
        raise ValueError("A discrete conversation checkpoint is required")
    thresholds = np.asarray(obj["thresholds"], dtype=np.float64)
    if thresholds.shape != (len(LABELS),) or not np.all((0 < thresholds) & (thresholds <= 1)):
        raise ValueError("Invalid event thresholds")
    joint = obj["variant"] == "joint"
    if joint:
        from .conversation_units import CUES

        if obj.get("unit_labels") != CUES or obj["frontend"] != "wavlm":
            raise ValueError("Incompatible conversation unit model")
    model = ConversationModel(obj["frontend"], joint=joint)
    model.load_state_dict(obj["weights"])
    model.eval()
    model.thresholds = thresholds
    model.fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    return model


def detections(values, threshold):
    on = values >= threshold
    on[1:-1] |= on[2:] & on[:-2]
    boundaries = np.diff(np.r_[False, on, False].astype(np.int8))
    return [
        (int(start), int(end))
        for start, end in zip(
            np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1), strict=True
        )
        if end - start >= 2
    ]

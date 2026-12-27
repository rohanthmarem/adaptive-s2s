from __future__ import annotations

import numpy as np

from .asr import WhisperASR, cached_model_path
from .types import Transcript


class BoundedMel:
    block_frames = 2048

    def __init__(self, extractor):
        self.extractor = extractor

    def __getattr__(self, name):
        return getattr(self.extractor, name)

    def __call__(self, waveform: np.ndarray, padding=160, chunk_length=None) -> np.ndarray:
        hop, size = self.hop_length, self.n_fft
        frames = (waveform.size + padding) // hop
        if frames <= self.block_frames or waveform.ndim != 1 or size % 2 or chunk_length is not None:
            return self.extractor(waveform, padding=padding, chunk_length=chunk_length)
        window = np.hanning(size + 1)[:-1].astype(np.float32)
        features = np.empty((len(self.mel_filters), frames), dtype=np.float32)
        blocks = (frames + self.block_frames - 1) // self.block_frames
        for index in range(blocks):
            start, stop = index * frames // blocks, (index + 1) * frames // blocks
            first = start * hop - size // 2
            last = (stop - 1) * hop + size // 2
            block = np.asarray(waveform[max(0, first) : last], dtype=np.float32)
            if last > waveform.size:
                block = np.pad(block, (0, padding))
            edges = max(0, -first), max(0, last - waveform.size - padding)
            if any(edges):
                block = np.pad(block, edges, mode="reflect")
            spectrum = self.stft(
                block[: last - first], size, hop, window=window, center=False, return_complex=True
            ).astype(np.complex64, copy=False)
            power = np.abs(spectrum)
            np.square(power, out=power)
            features[:, start:stop] = self.mel_filters @ power
        np.maximum(features, 1e-10, out=features)
        np.log10(features, out=features)
        np.maximum(features, features.max() - 8.0, out=features)
        features += 4.0
        features /= 4.0
        return features


class NoteASR(WhisperASR):
    def transcribe(self, audio16k: np.ndarray) -> Transcript:
        if self._model is None:
            from faster_whisper import WhisperModel
            from faster_whisper.utils import _MODELS

            path = cached_model_path(_MODELS.get(self.model_name, self.model_name))
            model = WhisperModel(
                path, device=self.device, compute_type=self.compute_type, local_files_only=True
            )
            model.feature_extractor = BoundedMel(model.feature_extractor)
            self._model = model
        return super().transcribe(audio16k)

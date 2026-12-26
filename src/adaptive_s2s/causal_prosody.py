from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .delivery_model import BANDS, HOP, MEL, RATE, STEPS

if TYPE_CHECKING:
    from .affect_runtime import AffectRuntime, AffectStream

TICK_S = (HOP * STEPS) / RATE  # 0.08 s (12.5 Hz)
FRAME_S = HOP / RATE  # 0.02 s (50 Hz)
WIN = HOP * 2  # 0.04 s (640 samples, strictly causal: past 20ms + current 20ms)
CAUSAL_FEATURES = BANDS + 10  # 32 mel + 10 explicit causal prosodic/evidence channels
CONTOUR_CHANNELS = 6  # [rel_pitch_st, pitch_slope, rel_db, voiced, hnr, spectral_tilt]
EVENT_LABELS = ("laugh", "filler")
UNIT_CUES = ("laugh", "filler", "inhale", "lengthening", "cutoff", "appeal")
STANCE_CUES = ("uncertain", "partial_agree", "disfluent_hesit")
AFFECT_LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "calm", "surprised")
RANKING_AXES = ("hesitation", "urgency")
RANKING_SUMMARY_DIM = 56
RANKING_BASELINE_MIN_TURNS = 10
RANKING_BASELINE_RAMP_TURNS = 15
RANKING_SUMMARY_NAMES = (
    "voiced_frac",
    "active_frac",
    "internal_pause_frac",
    "n_pauses_150ms",
    "max_pause_s",
    "n_bursts_per_s",
    "mean_burst_s",
    "max_burst_s",
    "onset_pause_s",
    "tail_voiced_ratio",
    "rel_pitch_mean",
    "rel_pitch_std",
    "rel_pitch_p90",
    "rel_pitch_p10",
    "rel_pitch_range",
    "pitch_slope_mean",
    "pitch_slope_std",
    "final_pitch_delta",
    "voicing_str_mean",
    "voicing_str_std",
    "rel_db_mean",
    "rel_db_std",
    "rel_db_p90",
    "rel_db_p10",
    "rel_db_tail_delta",
    "energy_delta_pos_mean",
    "energy_delta_std",
    "spectral_tilt_mean",
    "spectral_tilt_std",
    "mean_evidence",
    "ev_laugh_mean",
    "ev_laugh_max",
    "ev_laugh_p90",
    "ev_filler_mean",
    "ev_filler_max",
    "ev_filler_p90",
    "overlap_mean",
    *[f"unit_{k}" for k in UNIT_CUES],
    *[f"stance_{k}" for k in STANCE_CUES],
    *[f"affect_{k}" for k in AFFECT_LABELS],
    "affect_valence",
    "affect_arousal",
)
# Canonical Russell circumplex (valence, arousal) coordinates in [-1, 1]
AFFECT_VA_ANCHORS: dict[str, tuple[float, float]] = {
    "angry": (-0.75, 0.85),
    "disgusted": (-0.70, 0.30),
    "fearful": (-0.65, 0.75),
    "happy": (0.85, 0.65),
    "neutral": (0.00, 0.00),
    "sad": (-0.75, -0.55),
    "calm": (0.30, -0.60),
    "surprised": (0.25, 0.85),
}
WAVLM_DIM = 768

_HANNING = np.hanning(WIN).astype(np.float32)
_MIN_LAG = max(1, int(RATE / 550))  # 550 Hz ceiling (~29 samples)
_MAX_LAG = int(RATE / 65)  # 65 Hz floor (~246 samples)
_VOWEL_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)

V4_CAUSAL_MODEL = Path("out/causal_prosody_v4/student.pt")
DEFAULT_CAUSAL_MODEL = Path("out/causal_prosody_v5_rank/student.pt")
FALLBACK_CAUSAL_MODELS = (
    V4_CAUSAL_MODEL,
    Path("out/causal_prosody_v3/student.pt"),
    Path("out/causal_prosody/student.pt"),
)


def _approx_syllables(word: str) -> float:
    cleaned = re.sub(r"[^a-zA-Z]", "", word)
    if not cleaned:
        return 1.0
    groups = _VOWEL_RE.findall(cleaned)
    count = len(groups)
    if cleaned.lower().endswith("e") and count > 1:
        count -= 1
    return float(max(1, count))


def _escape_transcript(text: str) -> str:
    clean = " ".join(text.strip().split())
    return json.dumps(clean, ensure_ascii=False)


@dataclass
class CausalAcousticState:
    """Strictly past-only rolling acoustic & speaker-baseline state."""

    tail: np.ndarray = field(default_factory=lambda: np.zeros(HOP, dtype=np.float32))
    ref_db: float = -25.0
    floor_db: float = -65.0
    prev_rel_db: float = 0.0
    prev_prev_rel_db: float = 0.0
    voiced_pitches: deque[float] = field(default_factory=deque)
    voiced_sorted: list[float] = field(default_factory=list)
    recent_voiced_st: list[float] = field(default_factory=list)
    speaker_sps_ema: float = 4.2
    speaker_sps_seen: int = 0
    max_pitch_history: int = 250  # ~5s of voiced frames for past-only speaker baseline
    speaker_tick_ema: np.ndarray | None = None
    speaker_summary_ema: np.ndarray | None = None
    speaker_turns_seen: int = 0

    def clone(self) -> CausalAcousticState:
        return CausalAcousticState(
            tail=self.tail.copy(),
            ref_db=self.ref_db,
            floor_db=self.floor_db,
            prev_rel_db=self.prev_rel_db,
            prev_prev_rel_db=self.prev_prev_rel_db,
            voiced_pitches=deque(self.voiced_pitches),
            voiced_sorted=list(self.voiced_sorted),
            recent_voiced_st=list(self.recent_voiced_st),
            speaker_sps_ema=self.speaker_sps_ema,
            speaker_sps_seen=self.speaker_sps_seen,
            max_pitch_history=self.max_pitch_history,
            speaker_tick_ema=None if self.speaker_tick_ema is None else self.speaker_tick_ema.copy(),
            speaker_summary_ema=None if self.speaker_summary_ema is None else self.speaker_summary_ema.copy(),
            speaker_turns_seen=self.speaker_turns_seen,
        )


def _frame_pitch_autocorr(frames: np.ndarray, db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly per-frame causal autocorrelation pitch (F0 Hz) and periodicity strength."""
    n = len(frames)
    f0 = np.zeros(n, dtype=np.float32)
    strength = np.zeros(n, dtype=np.float32)
    if n == 0:
        return f0, strength

    active = np.flatnonzero(db > -62.0)
    if active.size == 0:
        return f0, strength

    seg = frames[active]
    seg = seg - seg.mean(axis=1, keepdims=True)
    # Zero-padded FFT autocorrelation for exact linear autocorrelation per 40ms frame
    fft_size = 1024
    spec = np.fft.rfft(seg, n=fft_size, axis=1)
    acf = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=fft_size, axis=1)[:, : _MAX_LAG + 2]
    r0 = np.maximum(acf[:, 0], 1e-12)
    norm_acf = acf / r0[:, None]

    window = norm_acf[:, _MIN_LAG : _MAX_LAG + 1]
    peak_idx = np.argmax(window, axis=1)
    peak_val = window[np.arange(len(active)), peak_idx]
    lags = peak_idx + _MIN_LAG

    # Parabolic peak interpolation inside the valid lag slice
    left = norm_acf[np.arange(len(active)), lags - 1]
    mid = peak_val
    right = norm_acf[np.arange(len(active)), lags + 1]
    denom = left - 2.0 * mid + right
    shift = np.where(np.abs(denom) > 1e-6, 0.5 * (left - right) / np.where(np.abs(denom) > 1e-6, denom, 1.0), 0.0)
    shift = np.clip(shift, -0.5, 0.5)
    refined_lag = lags.astype(np.float32) + shift.astype(np.float32)

    voiced = (peak_val >= 0.38) & (refined_lag >= _MIN_LAG) & (refined_lag <= _MAX_LAG)
    f0_active = np.where(voiced, RATE / np.maximum(refined_lag, 1.0), 0.0).astype(np.float32)
    f0[active] = f0_active
    strength[active] = np.clip(peak_val, 0.0, 1.0).astype(np.float32)
    return f0, strength


def extract_causal_frames(
    audio: np.ndarray,
    state: CausalAcousticState | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], CausalAcousticState]:
    """Extract strictly causal 20ms acoustic features with zero future lookahead.

    Frame t depends ONLY on samples up to (t + 1) * HOP and prior CausalAcousticState.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono 16 kHz audio")
    st = CausalAcousticState() if state is None else state
    count = len(x) // HOP
    if count == 0:
        empty_f = np.zeros((0, CAUSAL_FEATURES), dtype=np.float32)
        empty_1 = np.zeros(0, dtype=np.float32)
        return empty_f, {"db": empty_1, "f0": empty_1, "strength": empty_1, "rel_pitch_st": empty_1, "pitch_slope": empty_1, "spectral_tilt": empty_1, "evidence": empty_1}, st

    usable = x[: count * HOP]
    joined = np.concatenate([st.tail, usable])
    st.tail = usable[-HOP:].copy()

    frames = np.lib.stride_tricks.sliding_window_view(joined, WIN)[::HOP]
    db = (10.0 * np.log10(np.maximum(1e-12, np.mean(frames * frames, axis=1)))).astype(np.float32)
    spectrum = np.fft.rfft(frames * _HANNING, n=1024, axis=1)
    power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag).astype(np.float32)
    bands = (10.0 * np.log10(np.maximum(1e-12, power @ MEL))).astype(np.float32)
    f0, strength = _frame_pitch_autocorr(frames, db)

    # Spectral tilt: high-frequency band energy minus low-frequency band energy
    low_e = bands[:, :8].mean(axis=1)
    high_e = bands[:, 16:].mean(axis=1)
    tilt_raw = (high_e - low_e) / 20.0

    out = np.zeros((count, CAUSAL_FEATURES), dtype=np.float32)
    rel_db_arr = np.zeros(count, dtype=np.float32)
    rel_pitch_arr = np.zeros(count, dtype=np.float32)
    slope_arr = np.zeros(count, dtype=np.float32)
    evidence_arr = np.zeros(count, dtype=np.float32)

    for i in range(count):
        cur_db = float(db[i])
        # Past-only causal loudness envelope and noise-floor tracking
        if cur_db > st.ref_db:
            st.ref_db = 0.75 * st.ref_db + 0.25 * cur_db
        else:
            st.ref_db = 0.996 * st.ref_db + 0.004 * max(cur_db, -45.0)
        if cur_db < st.floor_db + 6.0:
            st.floor_db = 0.92 * st.floor_db + 0.08 * cur_db
        else:
            st.floor_db = 0.999 * st.floor_db + 0.001 * cur_db

        rel_db = (cur_db - st.ref_db + 12.0) / 12.0
        snr_db = cur_db - st.floor_db
        activity = 1.0 / (1.0 + math.exp(-0.35 * (snr_db - 10.0)))
        energy_delta = 0.5 * (rel_db - st.prev_prev_rel_db)
        st.prev_prev_rel_db = st.prev_rel_db
        st.prev_rel_db = rel_db

        cur_f0 = float(f0[i])
        cur_str = float(strength[i])
        is_voiced = cur_f0 > 0.0
        if is_voiced:
            st_val = 12.0 * math.log2(cur_f0 / 160.0)
            st.voiced_pitches.append(st_val)
            bisect.insort(st.voiced_sorted, st_val)
            if len(st.voiced_pitches) > st.max_pitch_history:
                old = st.voiced_pitches.popleft()
                idx = bisect.bisect_left(st.voiced_sorted, old)
                del st.voiced_sorted[idx]
            n_v = len(st.voiced_sorted)
            mid = n_v // 2
            center = st.voiced_sorted[mid] if n_v % 2 else 0.5 * (st.voiced_sorted[mid - 1] + st.voiced_sorted[mid])
            rel_st = st_val - center
            st.recent_voiced_st.append(st_val)
            if len(st.recent_voiced_st) > 5:
                del st.recent_voiced_st[:-5]
            if len(st.recent_voiced_st) >= 3:
                # Causal linear slope (semitones per 100ms) over past voiced frames
                slope = (st.recent_voiced_st[-1] - st.recent_voiced_st[0]) / max(1, len(st.recent_voiced_st) - 1)
            else:
                slope = 0.0
            pitch_feat = st_val / 9.0
            rel_pitch_feat = rel_st / 5.0
            slope_feat = slope / 3.0
        else:
            rel_st = 0.0
            slope = 0.0
            pitch_feat = 0.0
            rel_pitch_feat = 0.0
            slope_feat = 0.0

        # Per-frame evidence quality combines SNR and acoustic stability
        ev = float(np.clip((snr_db - 4.0) / 18.0, 0.0, 1.0)) * (0.4 + 0.6 * cur_str if is_voiced else 0.5)
        rel_db_arr[i] = rel_db * 12.0
        rel_pitch_arr[i] = rel_st
        slope_arr[i] = slope
        evidence_arr[i] = ev

        out[i, :BANDS] = (bands[i] - st.ref_db + 5.0) / 15.0
        out[i, BANDS + 0] = rel_db
        out[i, BANDS + 1] = pitch_feat
        out[i, BANDS + 2] = rel_pitch_feat
        out[i, BANDS + 3] = slope_feat
        out[i, BANDS + 4] = 1.0 if is_voiced else -1.0
        out[i, BANDS + 5] = cur_str * 2.0 - 1.0
        out[i, BANDS + 6] = float(tilt_raw[i])
        out[i, BANDS + 7] = energy_delta
        out[i, BANDS + 8] = activity * 2.0 - 1.0
        out[i, BANDS + 9] = ev * 2.0 - 1.0

    np.clip(out, -4.0, 4.0, out=out)
    aux = {
        "db": db,
        "rel_db": rel_db_arr,
        "f0": f0,
        "strength": strength,
        "rel_pitch_st": rel_pitch_arr,
        "pitch_slope": slope_arr,
        "spectral_tilt": tilt_raw.astype(np.float32),
        "evidence": evidence_arr,
    }
    return out, aux, st


def contour_targets_from_causal(frames_20ms: np.ndarray) -> np.ndarray:
    """Aggregate 20ms causal frames into 80ms tick contour targets (T_ticks, 6)."""
    n_ticks = len(frames_20ms) // STEPS
    if n_ticks == 0:
        return np.zeros((0, CONTOUR_CHANNELS), dtype=np.float32)
    trimmed = frames_20ms[: n_ticks * STEPS].reshape(n_ticks, STEPS, CAUSAL_FEATURES)
    # [rel_pitch_st, pitch_slope, rel_db, voiced, hnr, spectral_tilt]
    indices = [BANDS + 2, BANDS + 3, BANDS + 0, BANDS + 4, BANDS + 5, BANDS + 6]
    return trimmed[:, :, indices].mean(axis=1).astype(np.float32)


class ChannelLayerNorm(nn.Module):
    """Per-timestep channel-only LayerNorm (strictly causal: zero cross-time statistics)."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class CausalConvBlock(nn.Module):
    """Strictly causal left-padded residual dilated 1D convolution block."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = ChannelLayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = F.pad(x, (self.pad, 0))
        h = F.silu(self.norm1(self.conv1(h)))
        h = self.dropout(h)
        h = self.conv2(h)
        return x + h


class CausalUnitHead(nn.Module):
    """Strictly causal phrase-level head predicting 6 conversational cues from causal tick states.

    Pools strictly within each span's valid ticks using (mean, max, final_tick) — zero future lookahead.
    """

    def __init__(self, tick_dim: int = 128, hidden_dim: int = 64, n_cues: int = len(UNIT_CUES)):
        super().__init__()
        self.refine = CausalConvBlock(tick_dim, kernel_size=3, dilation=1, dropout=0.12)
        self.proj = nn.Sequential(
            nn.Linear(tick_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, n_cues),
        )

    def logits_from_spans(self, tick_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute phrase logits from (B, L, D) padded span tick states and (B, L) boolean mask."""
        h = self.refine(tick_states.transpose(1, 2)).transpose(1, 2)
        m = mask.unsqueeze(-1)
        count = mask.sum(dim=1).clamp_min(1)
        mean = (h * m).sum(dim=1) / count.unsqueeze(-1)
        peak = h.masked_fill(~m, -1e4).amax(dim=1)
        # Strictly final valid tick inside the span
        last_idx = (mask.long().cumsum(dim=1).argmax(dim=1)).clamp(0, h.shape[1] - 1)
        end = h[torch.arange(h.shape[0], device=h.device), last_idx]
        return self.proj(torch.cat((mean, peak, end), dim=-1))


class CausalAffectHead(nn.Module):
    """Strictly causal span-level multi-affect classifier (8 emotions) + continuous (valence, arousal) head.

    Pools strictly within each span's valid ticks using (mean, max, final_tick) — zero future lookahead.
    """

    def __init__(self, tick_dim: int = 128, hidden_dim: int = 96, n_classes: int = len(AFFECT_LABELS)):
        super().__init__()
        self.refine = CausalConvBlock(tick_dim, kernel_size=3, dilation=1, dropout=0.15)
        self.trunk = nn.Sequential(
            nn.Linear(tick_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.affect_out = nn.Linear(hidden_dim, n_classes)
        self.va_out = nn.Linear(hidden_dim, 2)

    def forward_spans(self, tick_states: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (affect_logits [B, 8], va_tanh [B, 2]) strictly from causal span tick states."""
        h = self.refine(tick_states.transpose(1, 2)).transpose(1, 2)
        m = mask.unsqueeze(-1)
        count = mask.sum(dim=1).clamp_min(1)
        mean = (h * m).sum(dim=1) / count.unsqueeze(-1)
        peak = h.masked_fill(~m, -1e4).amax(dim=1)
        last_idx = (mask.long().cumsum(dim=1).argmax(dim=1)).clamp(0, h.shape[1] - 1)
        end = h[torch.arange(h.shape[0], device=h.device), last_idx]
        z = self.trunk(torch.cat((mean, peak, end), dim=-1))
        return self.affect_out(z), torch.tanh(self.va_out(z))


class CausalRankingHead(nn.Module):
    def __init__(
        self,
        tick_dim: int = 128,
        summary_dim: int = RANKING_SUMMARY_DIM,
        n_axes: int = len(RANKING_AXES),
    ):
        super().__init__()
        self.tick_dim = tick_dim
        self.summary_dim = summary_dim
        self.feat_dim = summary_dim + tick_dim
        self.register_buffer("feat_mean", torch.zeros(self.feat_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(self.feat_dim, dtype=torch.float32))
        self.register_buffer("baseline_gamma", torch.zeros(n_axes, dtype=torch.float32))
        self.proj = nn.Linear(self.feat_dim, n_axes, bias=True)

    def set_feature_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        m = torch.as_tensor(mean, dtype=torch.float32, device=self.feat_mean.device)
        s = torch.as_tensor(std, dtype=torch.float32, device=self.feat_std.device).clamp_min(1e-3)
        self.feat_mean.copy_(m)
        self.feat_std.copy_(s)

    def set_baseline_gamma(self, gamma: Sequence[float]) -> None:
        g = torch.as_tensor(list(gamma), dtype=torch.float32, device=self.baseline_gamma.device)
        self.baseline_gamma.copy_(g)

    def forward_turns(
        self,
        tick_states: torch.Tensor,
        mask: torch.Tensor,
        summary: torch.Tensor,
        tick_base: torch.Tensor,
        summary_base: torch.Tensor,
        has_history: torch.Tensor,
    ) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(tick_states.dtype)
        count = m.sum(dim=1).clamp_min(1.0)
        h_mean = (tick_states * m).sum(dim=1) / count
        x = torch.cat((summary, h_mean), dim=-1)
        x_norm = ((x - self.feat_mean) / self.feat_std).clamp(-5.0, 5.0)
        x_base = torch.cat((summary_base, tick_base), dim=-1)
        x_base_norm = ((x_base - self.feat_mean) / self.feat_std).clamp(-5.0, 5.0)
        raw = self.proj(x_norm)
        base_score = F.linear(x_base_norm, self.proj.weight)
        return raw - self.baseline_gamma.unsqueeze(0) * has_history.view(-1, 1) * base_score


def extract_ranking_summary(
    frames_20ms: np.ndarray,
    aux: dict[str, np.ndarray],
    student: CausalProsodyStudent,
    pred: dict[str, np.ndarray],
    quantiles: ProsodyQuantiles,
    end_tick: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    hidden = pred["hidden"]
    tick_dim = int(student.event_head.in_features)
    n_ticks = len(hidden) if end_tick is None else max(0, min(int(end_tick), len(hidden)))
    if n_ticks == 0 or len(frames_20ms) < STEPS:
        return np.zeros(RANKING_SUMMARY_DIM, dtype=np.float32), np.zeros(tick_dim, dtype=np.float32)

    n_frames = min(len(frames_20ms), n_ticks * STEPS)
    f = frames_20ms[:n_frames]
    h = hidden[:n_ticks]
    ev = pred["event_probs"][:n_ticks]
    ov = pred.get("overlap_probs")
    ov_mean = float(np.mean(ov[:n_ticks])) if ov is not None and len(ov) >= n_ticks else 0.0

    f0 = aux["f0"][:n_frames]
    rel_pitch = aux["rel_pitch_st"][:n_frames]
    pitch_slope = aux["pitch_slope"][:n_frames]
    strength = aux["strength"][:n_frames]
    rel_db = aux["rel_db"][:n_frames]
    tilt = aux["spectral_tilt"][:n_frames]
    evidence = aux["evidence"][:n_frames]
    energy_delta = f[:, BANDS + 7]
    activity_raw = f[:, BANDS + 8]
    active = activity_raw > 0.0
    voiced = f0 > 0.0
    dur_s = max(FRAME_S, n_frames * FRAME_S)

    voiced_frac = float(voiced.mean())
    active_frac = float(active.mean())
    active_idx = np.flatnonzero(active)
    if active_idx.size >= 2:
        a0, a1 = int(active_idx[0]), int(active_idx[-1]) + 1
        interior = active[a0:a1]
        internal_pause_frac = float((~interior).mean())
        onset_pause_s = min(2.0, float(a0 * FRAME_S))
        runs_pause = []
        run = 0
        for flag in interior:
            if not flag:
                run += 1
            elif run > 0:
                runs_pause.append(run * FRAME_S)
                run = 0
        if run > 0:
            runs_pause.append(run * FRAME_S)
        n_pauses_150 = sum(1 for r in runs_pause if r >= 0.14) / dur_s
        max_pause_s = min(2.0, max(runs_pause)) if runs_pause else 0.0
    else:
        internal_pause_frac = 1.0 - active_frac
        onset_pause_s = min(2.0, dur_s)
        n_pauses_150 = 0.0
        max_pause_s = 0.0

    v_runs = []
    v_run = 0
    for flag in voiced:
        if flag:
            v_run += 1
        elif v_run > 0:
            v_runs.append(v_run * FRAME_S)
            v_run = 0
    if v_run > 0:
        v_runs.append(v_run * FRAME_S)
    n_bursts_per_s = len(v_runs) / dur_s
    mean_burst_s = min(2.0, float(np.mean(v_runs))) if v_runs else 0.0
    max_burst_s = min(2.5, float(np.max(v_runs))) if v_runs else 0.0
    tail_k = max(1, n_frames // 4)
    tail_voiced_ratio = float(voiced[-tail_k:].mean())
    mean_evidence = float(evidence.mean())

    if voiced.sum() >= 3:
        vp = rel_pitch[voiced]
        vs = pitch_slope[voiced]
        vst = strength[voiced]
        rp_mean = float(np.mean(vp))
        rp_std = float(np.std(vp))
        rp_p90 = float(np.percentile(vp, 90))
        rp_p10 = float(np.percentile(vp, 10))
        rp_range = rp_p90 - rp_p10
        ps_mean = float(np.mean(vs))
        ps_std = float(np.std(vs))
        k_end = max(2, min(len(vp) // 2, 8))
        final_pitch_delta = float(np.median(vp[-k_end:]) - np.median(vp[: max(1, len(vp) - k_end)]))
        str_mean = float(np.mean(vst))
        str_std = float(np.std(vst))
    else:
        rp_mean = rp_std = rp_p90 = rp_p10 = rp_range = 0.0
        ps_mean = ps_std = final_pitch_delta = 0.0
        str_mean = float(np.mean(strength))
        str_std = float(np.std(strength))

    db_mean = float(np.mean(rel_db))
    db_std = float(np.std(rel_db))
    db_p90 = float(np.percentile(rel_db, 90))
    db_p10 = float(np.percentile(rel_db, 10))
    db_tail_delta = float(np.mean(rel_db[-tail_k:]) - np.mean(rel_db[: max(1, n_frames - tail_k)]))
    pos_ed = energy_delta[energy_delta > 0]
    ed_pos_mean = float(np.mean(pos_ed)) if pos_ed.size else 0.0
    ed_std = float(np.std(energy_delta))
    tilt_mean = float(np.mean(tilt))
    tilt_std = float(np.std(tilt))

    ev_laugh_mean = float(ev[:, 0].mean())
    ev_laugh_max = float(ev[:, 0].max())
    ev_laugh_p90 = float(np.percentile(ev[:, 0], 90))
    ev_filler_mean = float(ev[:, 1].mean())
    ev_filler_max = float(ev[:, 1].max())
    ev_filler_p90 = float(np.percentile(ev[:, 1], 90))

    u_probs = student.predict_unit_span(h, 0, n_ticks) or {}
    st_probs = student.predict_stance_span(h, 0, n_ticks) or {}
    af = student.predict_affect_span(
        h,
        0,
        n_ticks,
        temperature=quantiles.affect_temperature,
        logit_bias=quantiles.affect_logit_bias or None,
    ) or {}
    af_probs = af.get("probs", {})

    vec = [
        voiced_frac,
        active_frac,
        internal_pause_frac,
        n_pauses_150,
        max_pause_s,
        n_bursts_per_s,
        mean_burst_s,
        max_burst_s,
        onset_pause_s,
        tail_voiced_ratio,
        rp_mean,
        rp_std,
        rp_p90,
        rp_p10,
        rp_range,
        ps_mean,
        ps_std,
        final_pitch_delta,
        str_mean,
        str_std,
        db_mean,
        db_std,
        db_p90,
        db_p10,
        db_tail_delta,
        ed_pos_mean,
        ed_std,
        tilt_mean,
        tilt_std,
        mean_evidence,
        ev_laugh_mean,
        ev_laugh_max,
        ev_laugh_p90,
        ev_filler_mean,
        ev_filler_max,
        ev_filler_p90,
        ov_mean,
        *[float(u_probs.get(k, 0.0)) for k in UNIT_CUES],
        *[float(st_probs.get(k, 0.0)) for k in STANCE_CUES],
        *[float(af_probs.get(k, 0.0)) for k in AFFECT_LABELS],
        float(af.get("valence", 0.0)),
        float(af.get("arousal", 0.0)),
    ]
    summary = np.asarray(vec, dtype=np.float32)
    summary = np.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0)
    mean_tick = np.asarray(h.mean(axis=0), dtype=np.float32)
    return summary, mean_tick


def get_speaker_ranking_baseline(
    state: CausalAcousticState,
    tick_dim: int = 128,
    min_turns: int = RANKING_BASELINE_MIN_TURNS,
    ramp_turns: int = RANKING_BASELINE_RAMP_TURNS,
) -> tuple[np.ndarray, np.ndarray, float]:
    if state.speaker_turns_seen <= 0 or state.speaker_tick_ema is None or state.speaker_summary_ema is None:
        return (
            np.zeros(tick_dim, dtype=np.float32),
            np.zeros(RANKING_SUMMARY_DIM, dtype=np.float32),
            0.0,
        )
    has_hist = float(np.clip((state.speaker_turns_seen - min_turns) / max(1, ramp_turns), 0.0, 1.0))
    return (
        state.speaker_tick_ema.astype(np.float32, copy=False),
        state.speaker_summary_ema.astype(np.float32, copy=False),
        has_hist,
    )


def update_speaker_ranking_baseline(
    state: CausalAcousticState,
    mean_tick: np.ndarray,
    summary: np.ndarray,
) -> None:
    if state.speaker_turns_seen <= 0 or state.speaker_tick_ema is None or state.speaker_summary_ema is None:
        state.speaker_tick_ema = mean_tick.astype(np.float32, copy=True)
        state.speaker_summary_ema = summary.astype(np.float32, copy=True)
    else:
        alpha = 0.40 if state.speaker_turns_seen < 3 else 0.20
        state.speaker_tick_ema = (1.0 - alpha) * state.speaker_tick_ema + alpha * mean_tick.astype(np.float32)
        state.speaker_summary_ema = (1.0 - alpha) * state.speaker_summary_ema + alpha * summary.astype(np.float32)
    state.speaker_turns_seen += 1


class CausalProsodyStudent(nn.Module):
    """Causal 20ms -> 80ms TCN student distilled from offline WavLM + AMI/SBC/CREMA-D/RAVDESS targets.

    Zero future lookahead: output at tick t depends strictly on 20ms frames <= 4*t + 3.
    """

    def __init__(
        self,
        in_features: int = CAUSAL_FEATURES,
        frame_dim: int = 96,
        tick_dim: int = 128,
        teacher_dim: int = WAVLM_DIM,
        with_unit_head: bool = False,
        with_stance_head: bool = False,
        with_overlap_head: bool = False,
        with_affect_head: bool = False,
        with_ranking_head: bool = False,
        ranking_summary_dim: int = RANKING_SUMMARY_DIM,
    ):
        super().__init__()
        self.in_features = in_features
        self.with_unit_head = with_unit_head
        self.with_stance_head = with_stance_head
        self.with_overlap_head = with_overlap_head
        self.with_affect_head = with_affect_head
        self.with_ranking_head = with_ranking_head
        self.ranking_summary_dim = ranking_summary_dim
        self.frame_in = nn.Sequential(
            nn.Conv1d(in_features, frame_dim, 1),
            ChannelLayerNorm(frame_dim),
            nn.SiLU(),
        )
        self.frame_blocks = nn.Sequential(
            CausalConvBlock(frame_dim, kernel_size=3, dilation=1, dropout=0.1),
            CausalConvBlock(frame_dim, kernel_size=3, dilation=2, dropout=0.1),
            CausalConvBlock(frame_dim, kernel_size=3, dilation=4, dropout=0.1),
        )
        # Strict non-overlapping causal downsample from 50 Hz (20ms) to 12.5 Hz (80ms)
        self.downsample = nn.Sequential(
            nn.Conv1d(frame_dim, tick_dim, kernel_size=STEPS, stride=STEPS),
            ChannelLayerNorm(tick_dim),
            nn.SiLU(),
        )
        self.tick_blocks = nn.Sequential(
            CausalConvBlock(tick_dim, kernel_size=3, dilation=1, dropout=0.12),
            CausalConvBlock(tick_dim, kernel_size=3, dilation=2, dropout=0.12),
            CausalConvBlock(tick_dim, kernel_size=3, dilation=4, dropout=0.12),
            CausalConvBlock(tick_dim, kernel_size=3, dilation=8, dropout=0.12),
        )
        self.teacher_head = nn.Sequential(
            nn.Linear(tick_dim, 256),
            nn.SiLU(),
            nn.Linear(256, teacher_dim),
        )
        self.contour_head = nn.Linear(tick_dim, CONTOUR_CHANNELS)
        self.event_head = nn.Linear(tick_dim, len(EVENT_LABELS))
        self.unit_head = CausalUnitHead(tick_dim=tick_dim) if with_unit_head else None
        self.stance_head = CausalUnitHead(tick_dim=tick_dim, n_cues=len(STANCE_CUES)) if with_stance_head else None
        self.overlap_head = nn.Linear(tick_dim, 1) if with_overlap_head else None
        self.affect_head = CausalAffectHead(tick_dim=tick_dim) if with_affect_head else None
        self.ranking_head = (
            CausalRankingHead(tick_dim=tick_dim, summary_dim=ranking_summary_dim) if with_ranking_head else None
        )

    def encode_ticks(self, frames_20ms: torch.Tensor) -> torch.Tensor:
        """Encode (B, T_20ms, F) -> (B, T_80ms, tick_dim) strictly causally."""
        t_usable = (frames_20ms.shape[1] // STEPS) * STEPS
        if t_usable == 0:
            return frames_20ms.new_zeros((frames_20ms.shape[0], 0, self.event_head.in_features))
        x = frames_20ms[:, :t_usable, :].transpose(1, 2)  # (B, F, T_20ms)
        h20 = self.frame_blocks(self.frame_in(x))
        h80 = self.tick_blocks(self.downsample(h20))
        return h80.transpose(1, 2)  # (B, T_80ms, tick_dim)

    def forward(self, frames_20ms: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encode_ticks(frames_20ms)
        out = {
            "hidden": h,
            "teacher": self.teacher_head(h),
            "contour": self.contour_head(h),
            "event_logits": self.event_head(h),
        }
        if self.overlap_head is not None:
            out["overlap_logits"] = self.overlap_head(h).squeeze(-1)
        return out

    @torch.inference_mode()
    def predict_events(self, frames_20ms: np.ndarray) -> dict[str, np.ndarray]:
        if len(frames_20ms) < STEPS:
            res = {
                "event_probs": np.zeros((0, len(EVENT_LABELS)), dtype=np.float32),
                "contour": np.zeros((0, CONTOUR_CHANNELS), dtype=np.float32),
                "hidden": np.zeros((0, self.event_head.in_features), dtype=np.float32),
            }
            if self.overlap_head is not None:
                res["overlap_probs"] = np.zeros(0, dtype=np.float32)
            return res
        device = next(self.parameters()).device
        t = torch.from_numpy(np.asarray(frames_20ms, dtype=np.float32))[None].to(device)
        out = self.forward(t)
        res = {
            "event_probs": out["event_logits"][0].sigmoid().cpu().numpy(),
            "contour": out["contour"][0].cpu().numpy(),
            "hidden": out["hidden"][0].cpu().numpy(),
        }
        if "overlap_logits" in out:
            res["overlap_probs"] = out["overlap_logits"][0].sigmoid().cpu().numpy()
        return res

    @torch.inference_mode()
    def predict_unit_span(self, hidden_ticks: np.ndarray, start_tick: int, end_tick: int) -> dict[str, float] | None:
        if self.unit_head is None or len(hidden_ticks) == 0:
            return None
        a = max(0, min(start_tick, len(hidden_ticks) - 1))
        b = max(a + 1, min(end_tick, len(hidden_ticks)))
        sub = hidden_ticks[a:b]
        device = next(self.parameters()).device
        z = torch.from_numpy(np.asarray(sub, dtype=np.float32))[None].to(device)
        mask = torch.ones((1, len(sub)), dtype=torch.bool, device=device)
        probs = self.unit_head.logits_from_spans(z, mask).sigmoid()[0].cpu().tolist()
        return {name: float(p) for name, p in zip(UNIT_CUES, probs, strict=True)}

    @torch.inference_mode()
    def predict_stance_span(self, hidden_ticks: np.ndarray, start_tick: int, end_tick: int) -> dict[str, float] | None:
        if self.stance_head is None or len(hidden_ticks) == 0:
            return None
        a = max(0, min(start_tick, len(hidden_ticks) - 1))
        b = max(a + 1, min(end_tick, len(hidden_ticks)))
        sub = hidden_ticks[a:b]
        device = next(self.parameters()).device
        z = torch.from_numpy(np.asarray(sub, dtype=np.float32))[None].to(device)
        mask = torch.ones((1, len(sub)), dtype=torch.bool, device=device)
        probs = self.stance_head.logits_from_spans(z, mask).sigmoid()[0].cpu().tolist()
        return {name: float(p) for name, p in zip(STANCE_CUES, probs, strict=True)}

    @torch.inference_mode()
    def predict_affect_span(
        self,
        hidden_ticks: np.ndarray,
        start_tick: int,
        end_tick: int,
        temperature: float = 1.0,
        logit_bias: Sequence[float] | None = None,
    ) -> dict | None:
        if self.affect_head is None or len(hidden_ticks) == 0:
            return None
        a = max(0, min(start_tick, len(hidden_ticks) - 1))
        b = max(a + 1, min(end_tick, len(hidden_ticks)))
        sub = hidden_ticks[a:b]
        device = next(self.parameters()).device
        z = torch.from_numpy(np.asarray(sub, dtype=np.float32))[None].to(device)
        mask = torch.ones((1, len(sub)), dtype=torch.bool, device=device)
        logits, va = self.affect_head.forward_spans(z, mask)
        temp = max(float(temperature), 0.1)
        adj = logits[0] / temp
        if logit_bias is not None and len(logit_bias) == len(AFFECT_LABELS):
            adj = adj + torch.tensor(logit_bias, dtype=adj.dtype, device=adj.device)
        probs = F.softmax(adj, dim=-1).cpu().tolist()
        va_list = va[0].cpu().tolist()
        return {
            "probs": {name: float(p) for name, p in zip(AFFECT_LABELS, probs, strict=True)},
            "valence": float(va_list[0]),
            "arousal": float(va_list[1]),
        }

    @torch.inference_mode()
    def predict_ranking_turn(
        self,
        hidden_ticks: np.ndarray,
        summary: np.ndarray,
        tick_base: np.ndarray,
        summary_base: np.ndarray,
        has_history: float,
        start_tick: int = 0,
        end_tick: int | None = None,
    ) -> dict[str, float] | None:
        if self.ranking_head is None or len(hidden_ticks) == 0:
            return None
        b_end = len(hidden_ticks) if end_tick is None else int(end_tick)
        a = max(0, min(int(start_tick), len(hidden_ticks) - 1))
        b = max(a + 1, min(b_end, len(hidden_ticks)))
        sub = hidden_ticks[a:b]
        device = next(self.parameters()).device
        z = torch.from_numpy(np.asarray(sub, dtype=np.float32))[None].to(device)
        mask = torch.ones((1, len(sub)), dtype=torch.bool, device=device)
        u = torch.from_numpy(np.asarray(summary, dtype=np.float32))[None].to(device)
        tb = torch.from_numpy(np.asarray(tick_base, dtype=np.float32))[None].to(device)
        sb = torch.from_numpy(np.asarray(summary_base, dtype=np.float32))[None].to(device)
        hh = torch.tensor([[float(has_history)]], dtype=torch.float32, device=device)
        logits = self.ranking_head.forward_turns(z, mask, u, tb, sb, hh)[0]
        probs = logits.sigmoid().cpu().tolist()
        raw = logits.cpu().tolist()
        return {
            "hesitation_logit": float(raw[0]),
            "urgency_logit": float(raw[1]),
            "hesitation_score": float(probs[0]),
            "urgency_score": float(probs[1]),
        }


@dataclass
class ProsodyQuantiles:
    """Per-factor quantile bin edges and calibrated thresholds fit strictly on validation/OOF data."""

    terminal_rise_st: float = 1.6
    terminal_fall_st: float = -1.6
    length_short_ratio: float = 0.72
    length_long_ratio: float = 1.38
    rate_slower_ratio: float = 0.82
    rate_faster_ratio: float = 1.22
    energy_quiet_db: float = -3.0
    energy_loud_db: float = 3.5
    filler_threshold: float = 0.55
    appeal_threshold: float = 0.55
    lengthening_threshold: float = 0.55
    cutoff_threshold: float = 0.60
    inhale_threshold: float = 0.60
    uncertain_threshold: float = 0.65
    partial_agree_threshold: float = 0.65
    disfluent_hesit_threshold: float = 0.60
    overlap_threshold: float = 0.65
    affect_temperature: float = 1.0
    affect_min_prob: float = 0.25
    affect_margin: float = 0.0
    affect_top2_margin: float = 0.0
    affect_logit_bias: tuple[float, ...] = ()
    valence_pos_thr: float = 0.22
    valence_neg_thr: float = -0.22
    arousal_high_thr: float = 0.28
    arousal_low_thr: float = -0.25
    ranking_hesitation_high_thr: float = 0.65
    ranking_urgency_high_thr: float = 0.65

    @classmethod
    def from_dict(cls, data: dict | None) -> ProsodyQuantiles:
        if not data:
            return cls()
        known = {}
        for k, v in data.items():
            if not hasattr(cls, k):
                continue
            if k == "affect_logit_bias":
                known[k] = tuple(float(x) for x in (v or ()))
            else:
                known[k] = float(v)
        return cls(**known)


def load_causal_student(path: Path = DEFAULT_CAUSAL_MODEL) -> tuple[CausalProsodyStudent, ProsodyQuantiles, str]:
    path = Path(path)
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(obj, dict) or "weights" not in obj:
        raise ValueError("Invalid causal prosody checkpoint")
    has_unit = bool(obj.get("with_unit_head")) or any(k.startswith("unit_head.") for k in obj["weights"])
    has_stance = bool(obj.get("with_stance_head")) or any(k.startswith("stance_head.") for k in obj["weights"])
    has_overlap = bool(obj.get("with_overlap_head")) or any(k.startswith("overlap_head.") for k in obj["weights"])
    has_affect = bool(obj.get("with_affect_head")) or any(k.startswith("affect_head.") for k in obj["weights"])
    has_ranking = bool(obj.get("with_ranking_head")) or any(k.startswith("ranking_head.") for k in obj["weights"])
    model = CausalProsodyStudent(
        in_features=int(obj.get("in_features", CAUSAL_FEATURES)),
        frame_dim=int(obj.get("frame_dim", 96)),
        tick_dim=int(obj.get("tick_dim", 128)),
        teacher_dim=int(obj.get("teacher_dim", WAVLM_DIM)),
        with_unit_head=has_unit,
        with_stance_head=has_stance,
        with_overlap_head=has_overlap,
        with_affect_head=has_affect,
        with_ranking_head=has_ranking,
        ranking_summary_dim=int(obj.get("ranking_summary_dim", RANKING_SUMMARY_DIM)),
    )
    model.load_state_dict(obj["weights"])
    model.eval()
    quantiles = ProsodyQuantiles.from_dict(obj.get("quantiles"))
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    model.checkpoint_sha = fingerprint
    return model, quantiles, fingerprint


@dataclass
class SpanCue:
    word_start: int  # 1-indexed inclusive
    word_end: int  # 1-indexed inclusive
    terminal: str  # rise | fall | flat | unknown
    length: str  # short | usual | long | unknown
    rate: str  # slower | stable | faster | unknown
    evidence: str  # good | noisy | overlap | missing
    energy: str = "usual"  # quiet | usual | loud
    filler_likely: bool = False
    appeal_likely: bool = False
    cutoff_likely: bool = False
    inhale_likely: bool = False
    uncertain_likely: bool = False
    overlap_prob: float = 0.0
    tone: str = ""  # "" (legacy) or calibrated observable affect label: neutral|calm|happy|sad|angry|fearful|disgusted|surprised
    valence: float = 0.0
    arousal: float = 0.0
    valence_bin: str = "mid"  # neg | mid | pos
    arousal_bin: str = "mid"  # low | mid | high
    unit_probs: dict[str, float] = field(default_factory=dict)
    stance_probs: dict[str, float] = field(default_factory=dict)
    affect_probs: dict[str, float] = field(default_factory=dict)
    hesitation_score: float = 0.0
    activation_score: float = 0.0
    urgency_score: float = 0.0
    hesitation_likely: bool = False
    urgency_likely: bool = False
    ranking_active: bool = False

    def to_compact_str(self) -> str:
        # Gate unreliable acoustic attributes when evidence is missing/noisy/overlap so downstream LLMs cannot overfit noise
        if self.evidence != "good":
            return f"evidence={self.evidence}"
        span = f"w{self.word_start}" if self.word_start == self.word_end else f"w{self.word_start}-w{self.word_end}"
        parts = [
            span,
            f"terminal={self.terminal}",
            f"length={self.length}",
            f"rate={self.rate}",
        ]
        if self.energy != "usual":
            parts.append(f"energy={self.energy}")
        if self.tone:
            parts.append(f"tone={self.tone}")
        if self.valence_bin != "mid":
            parts.append(f"valence={self.valence_bin}")
        if self.arousal_bin != "mid":
            parts.append(f"arousal={self.arousal_bin}")
        if self.hesitation_likely:
            parts.append("hesitation=high")
        if self.urgency_likely:
            parts.append("urgency=high")
        if self.appeal_likely:
            parts.append("appeal=high")
        if self.uncertain_likely:
            parts.append("uncertain=likely")
        if self.cutoff_likely:
            parts.append("cutoff=likely")
        if self.inhale_likely:
            parts.append("inhale=likely")
        if self.filler_likely:
            parts.append("filler=likely")
        parts.append(f"evidence={self.evidence}")
        return " ".join(parts)


@dataclass
class StyleDirective:
    """Deterministic local output delivery directive for Talker (no inline text tags)."""

    speed: float = 1.0
    instruct: str = "calm, natural, direct"
    clarify_hint: bool = False
    evidence: str = "good"
    tone: str = "neutral"


@dataclass
class TurnProsody:
    transcript: str
    spans: list[SpanCue]
    formatted: str
    style: StyleDirective
    hesitation_score: float
    activation_score: float
    evidence: str
    elapsed_ms: float = 0.0
    urgency_score: float = 0.0
    ranking_logits: dict[str, float] = field(default_factory=dict)
    acoustic_units: dict | None = None

    def to_dict(self) -> dict:
        out = {
            "transcript": self.transcript,
            "spans": [asdict(s) for s in self.spans],
            "formatted": self.formatted,
            "style": asdict(self.style),
            "hesitation_score": round(self.hesitation_score, 4),
            "activation_score": round(self.activation_score, 4),
            "evidence": self.evidence,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }
        if self.ranking_logits:
            out["urgency_score"] = round(self.urgency_score, 4)
            out["ranking_logits"] = {k: round(v, 4) for k, v in self.ranking_logits.items()}
        if self.acoustic_units is not None:
            out["acoustic_units"] = self.acoustic_units
        return out


def _bin_terminal(f0: np.ndarray, q: ProsodyQuantiles) -> str:
    voiced = f0[f0 > 0]
    if voiced.size < 3:
        return "unknown"
    st = 12.0 * np.log2(voiced / 160.0)
    # Compare final 35% of voiced frames (or last 4 frames) against earlier part of span
    k = max(2, min(len(st) // 2, 5))
    delta = float(np.median(st[-k:]) - np.median(st[: max(1, len(st) - k)]))
    if delta >= q.terminal_rise_st:
        return "rise"
    if delta <= q.terminal_fall_st:
        return "fall"
    return "flat"


def _analyze_span(
    words: Sequence[tuple[str, float, float]],
    word_slice: tuple[int, int],  # 0-indexed [a, b)
    aux: dict[str, np.ndarray],
    event_probs: np.ndarray | None,
    speaker_sps: float,
    q: ProsodyQuantiles,
    student: CausalProsodyStudent | None = None,
    hidden_ticks: np.ndarray | None = None,
    overlap_probs: np.ndarray | None = None,
    affect_stream: AffectStream | None = None,
) -> SpanCue:
    a, b = word_slice
    sub = words[a:b]
    start_s = max(0.0, float(sub[0][1]))
    end_s = max(start_s + FRAME_S, float(sub[-1][2]))
    f_start = max(0, int(round(start_s / FRAME_S)))
    f_end = min(len(aux["f0"]), max(f_start + 1, int(round(end_s / FRAME_S))))

    span_f0 = aux["f0"][f_start:f_end]
    span_db = aux["db"][f_start:f_end]
    span_ev = aux["evidence"][f_start:f_end]

    duration_s = max(FRAME_S, end_s - start_s)
    if span_f0.size < 4 or duration_s < 0.12:
        return SpanCue(
            word_start=a + 1,
            word_end=b,
            terminal="unknown",
            length="unknown",
            rate="unknown",
            evidence="missing",
        )

    mean_ev = float(span_ev.mean()) if span_ev.size else 0.0
    voiced_ratio = float((span_f0 > 0).mean()) if span_f0.size else 0.0
    if mean_ev < 0.18 or voiced_ratio < 0.15:
        evidence = "missing"
    elif mean_ev < 0.42 or voiced_ratio < 0.30:
        evidence = "noisy"
    else:
        evidence = "good"

    terminal = _bin_terminal(span_f0, q) if evidence != "missing" else "unknown"

    syllables = sum(_approx_syllables(w) for w, _, _ in sub)
    sps = syllables / max(duration_s, 0.08)
    rate_ratio = sps / max(speaker_sps, 1.5)
    if rate_ratio <= q.rate_slower_ratio:
        rate = "slower"
    elif rate_ratio >= q.rate_faster_ratio:
        rate = "faster"
    else:
        rate = "stable"

    # Final-word duration residual relative to expected duration at speaker baseline rate
    last_word, lw_s, lw_e = sub[-1]
    lw_dur = max(0.02, float(lw_e) - float(lw_s))
    expected_lw_dur = _approx_syllables(last_word) / max(speaker_sps, 1.5)
    len_ratio = lw_dur / max(expected_lw_dur, 0.08)
    if len_ratio >= q.length_long_ratio:
        length = "long"
    elif len_ratio <= q.length_short_ratio:
        length = "short"
    else:
        length = "usual"

    # Past-only peak-normalized energy level (dB relative to causal ref_db - 12 dB)
    span_rel_db = aux["rel_db"][f_start:f_end] if "rel_db" in aux else (span_db - float(np.median(aux["db"])))
    span_level = float(np.percentile(span_rel_db, 75)) if span_rel_db.size else 0.0
    if span_level >= q.energy_loud_db:
        energy = "loud"
    elif span_level <= q.energy_quiet_db:
        energy = "quiet"
    else:
        energy = "usual"
    db_diff = span_level

    filler_prob = 0.0
    overlap_prob = 0.0
    t0 = max(0, int(round(start_s / TICK_S)))
    t1 = max(t0 + 1, int(round(end_s / TICK_S)))
    if event_probs is not None and len(event_probs) > 0:
        t1_c = min(len(event_probs), t1)
        filler_prob = float(event_probs[t0:t1_c, 1].max()) if t1_c > t0 else 0.0
    if overlap_probs is not None and len(overlap_probs) > 0:
        t1_c = min(len(overlap_probs), t1)
        if t1_c > t0:
            overlap_prob = float(np.mean(overlap_probs[t0:t1_c]))
            if evidence == "good" and overlap_prob >= q.overlap_threshold:
                evidence = "overlap"

    unit_probs: dict[str, float] = {}
    stance_probs: dict[str, float] = {}
    affect_probs: dict[str, float] = {}
    tone = ""
    valence = 0.0
    arousal = 0.0
    valence_bin = "mid"
    arousal_bin = "mid"
    if student is not None and hidden_ticks is not None and len(hidden_ticks) > 0:
        u = student.predict_unit_span(hidden_ticks, t0, t1)
        if u:
            unit_probs = {k: round(v, 4) for k, v in u.items()}
        st_p = student.predict_stance_span(hidden_ticks, t0, t1)
        if st_p:
            stance_probs = {k: round(v, 4) for k, v in st_p.items()}
        # Strictly causal full-turn affect pooling (up to end of finalized turn if this is the final span, else t1)
        aff_end = len(hidden_ticks) if b == len(words) else t1
        af = affect_stream.predict(aff_end) if affect_stream is not None else student.predict_affect_span(
            hidden_ticks,
            0,
            aff_end,
            temperature=q.affect_temperature,
            logit_bias=q.affect_logit_bias or None,
        )
        if af:
            affect_probs = {k: round(v, 4) for k, v in af["probs"].items()}
            valence = float(af["valence"])
            arousal = float(af["arousal"])
            if evidence == "good":
                non_neu = sorted(
                    ((k, float(v)) for k, v in af["probs"].items() if k != "neutral"),
                    key=lambda kv: kv[1],
                    reverse=True,
                )
                best_k, best_p = non_neu[0]
                second_p = non_neu[1][1] if len(non_neu) > 1 else 0.0
                p_neu = float(af["probs"].get("neutral", 0.0))
                if affect_stream is not None and max(best_p, p_neu) < affect_stream.runtime.tone_threshold:
                    tone = ""
                elif best_p >= q.affect_min_prob and best_p >= p_neu + q.affect_margin:
                    if q.affect_top2_margin > 0.0 and (best_p - second_p) < q.affect_top2_margin:
                        # Ambiguous non-neutral tie: abstain from hard discrete tone and let continuous valence/arousal carry signal
                        tone = ""
                    else:
                        tone = best_k
                else:
                    tone = "neutral"
                if valence >= q.valence_pos_thr:
                    valence_bin = "pos"
                elif valence <= q.valence_neg_thr:
                    valence_bin = "neg"
                if arousal >= q.arousal_high_thr:
                    arousal_bin = "high"
                elif arousal <= q.arousal_low_thr:
                    arousal_bin = "low"

    filler_likely = filler_prob >= q.filler_threshold or unit_probs.get("filler", 0.0) >= q.filler_threshold
    appeal_likely = evidence == "good" and unit_probs.get("appeal", 0.0) >= q.appeal_threshold
    cutoff_likely = evidence == "good" and unit_probs.get("cutoff", 0.0) >= q.cutoff_threshold
    inhale_likely = evidence == "good" and unit_probs.get("inhale", 0.0) >= q.inhale_threshold
    # Only emit uncertain=likely when stance head is strictly calibrated (never from v3's 0.25 floor shortcut when affect_head is active)
    unc_thr = max(0.55, q.uncertain_threshold) if affect_probs else q.uncertain_threshold
    part_thr = max(0.55, q.partial_agree_threshold) if affect_probs else q.partial_agree_threshold
    uncertain_likely = evidence == "good" and (
        stance_probs.get("uncertain", 0.0) >= unc_thr
        or stance_probs.get("partial_agree", 0.0) >= part_thr
    )
    if evidence == "good" and length == "usual" and unit_probs.get("lengthening", 0.0) >= q.lengthening_threshold:
        length = "long"

    # Continuous observable composite scores (strictly non-diagnostic)
    hesitation = 0.0
    if terminal == "rise" or appeal_likely:
        hesitation += 0.30
    elif terminal == "flat":
        hesitation += 0.15
    if length == "long":
        hesitation += 0.25
    if rate == "slower":
        hesitation += 0.15
    if filler_likely:
        hesitation += 0.20
    if cutoff_likely:
        hesitation += 0.20
    if inhale_likely:
        hesitation += 0.10
    if uncertain_likely:
        hesitation += 0.25
    if stance_probs.get("disfluent_hesit", 0.0) >= q.disfluent_hesit_threshold:
        hesitation += 0.15
    hesitation = float(np.clip(hesitation, 0.0, 1.0)) if evidence == "good" else 0.0

    pitch_range = 0.0
    voiced_f0 = span_f0[span_f0 > 0]
    if voiced_f0.size >= 3:
        st = 12.0 * np.log2(voiced_f0 / 160.0)
        pitch_range = float(np.percentile(st, 90) - np.percentile(st, 10))
    activation = float(np.clip(0.35 * (rate_ratio - 0.7) + 0.06 * pitch_range + 0.04 * (db_diff + 4.0), 0.0, 1.0))
    if evidence == "missing":
        activation = 0.0

    return SpanCue(
        word_start=a + 1,
        word_end=b,
        terminal=terminal,
        length=length,
        rate=rate,
        evidence=evidence,
        energy=energy,
        filler_likely=filler_likely,
        appeal_likely=appeal_likely,
        cutoff_likely=cutoff_likely,
        inhale_likely=inhale_likely,
        uncertain_likely=uncertain_likely,
        overlap_prob=round(overlap_prob, 4),
        tone=tone,
        valence=round(valence, 4),
        arousal=round(arousal, 4),
        valence_bin=valence_bin,
        arousal_bin=arousal_bin,
        unit_probs=unit_probs,
        stance_probs=stance_probs,
        affect_probs=affect_probs,
        hesitation_score=hesitation,
        activation_score=activation,
    )


def format_cue_suffix(transcript: str, spans: Sequence[SpanCue], max_spans: int = 2) -> str:
    """Format escaped transcript + sparse word-indexed cue suffix (cache-prefix friendly)."""
    escaped = _escape_transcript(transcript)
    if not spans:
        return f"{escaped} evidence=missing"
    chosen = list(spans)[:max_spans]
    return f"{escaped} " + " ; ".join(s.to_compact_str() for s in chosen)


def style_directive_from_cues(spans: Sequence[SpanCue]) -> StyleDirective:
    """Deterministic output style mapping from observable cues (never emits text tags)."""
    if not spans or all(s.evidence == "missing" for s in spans):
        return StyleDirective(speed=1.0, instruct="calm, natural, direct", clarify_hint=False, evidence="missing", tone="neutral")
    valid = [s for s in spans if s.evidence != "missing"]
    if any(s.evidence == "good" for s in valid):
        best_ev = "good"
    elif any(s.evidence == "overlap" for s in valid):
        best_ev = "overlap"
    else:
        best_ev = "noisy"
    max_hes = max(s.hesitation_score for s in valid)
    max_act = max(s.activation_score for s in valid)
    last_good = next((s for s in reversed(valid) if s.evidence == "good"), None)
    tone = (last_good.tone or "neutral") if last_good is not None else "neutral"

    if best_ev != "good":
        return StyleDirective(speed=1.0, instruct="calm, natural, direct", clarify_hint=False, evidence=best_ev, tone="neutral")

    if last_good is not None and last_good.ranking_active:
        if last_good.urgency_likely and last_good.hesitation_likely:
            return StyleDirective(speed=1.0, instruct="brief, clear, reassuring", clarify_hint=True, evidence=best_ev, tone=tone)
        if last_good.hesitation_likely:
            return StyleDirective(speed=0.94, instruct="gentle, unhurried, reassuring", clarify_hint=True, evidence=best_ev, tone=tone)
        if last_good.urgency_likely:
            distressed = tone in {"angry", "fearful", "sad", "disgusted"}
            return StyleDirective(speed=1.0 if distressed else 1.06, instruct="steady, concise, direct", clarify_hint=False, evidence=best_ev, tone=tone)

    if tone == "angry":
        return StyleDirective(speed=0.95, instruct="calm, steady, grounded, matter-of-fact", clarify_hint=False, evidence=best_ev, tone=tone)
    if tone == "sad":
        return StyleDirective(speed=0.92, instruct="soft, gentle, warm, unhurried", clarify_hint=False, evidence=best_ev, tone=tone)
    if tone == "fearful":
        return StyleDirective(speed=0.94, instruct="calm, reassuring, clear, unhurried", clarify_hint=True, evidence=best_ev, tone=tone)
    if tone == "disgusted":
        return StyleDirective(speed=0.97, instruct="steady, understanding, grounded", clarify_hint=False, evidence=best_ev, tone=tone)
    if tone == "happy":
        return StyleDirective(speed=1.05, instruct="warm, bright, engaged, upbeat", clarify_hint=False, evidence=best_ev, tone=tone)
    if tone == "surprised":
        return StyleDirective(speed=1.02, instruct="engaged, clear, responsive", clarify_hint=False, evidence=best_ev, tone=tone)
    if tone == "calm":
        return StyleDirective(speed=0.98, instruct="relaxed, smooth, natural", clarify_hint=False, evidence=best_ev, tone=tone)
    if last_good is not None and last_good.ranking_active:
        max_hes = 0.0
    if max_hes >= 0.55:
        return StyleDirective(
            speed=0.94,
            instruct="gentle, unhurried, reassuring, open-ended",
            clarify_hint=True,
            evidence=best_ev,
            tone=tone,
        )
    if max_act >= 0.72:
        return StyleDirective(
            speed=1.05,
            instruct="crisp, engaged, concise",
            clarify_hint=False,
            evidence=best_ev,
            tone=tone,
        )
    return StyleDirective(speed=1.0, instruct="calm, natural, direct", clarify_hint=False, evidence=best_ev, tone=tone)


class CausalProsodyAnalyzer:
    """Turn-level strictly causal prosody analyzer with persistent speaker baseline."""

    def __init__(
        self,
        student: CausalProsodyStudent | None = None,
        quantiles: ProsodyQuantiles | None = None,
        max_spans: int = 2,
        affect: AffectRuntime | None = None,
    ):
        if affect is not None and student is None:
            raise ValueError("An affect encoder requires the base prosody student")
        if affect is not None and affect.rank_fusion is not None:
            if affect.rank_fusion["base_sha"] != getattr(student, "checkpoint_sha", None):
                raise ValueError("Ranking fusion requires the matching base prosody student")
        self.affect = affect
        self.student = student
        self.quantiles = quantiles or ProsodyQuantiles()
        self.max_spans = max_spans
        self.state = CausalAcousticState()

    @classmethod
    def from_checkpoint(
        cls, path: Path | None = None, max_spans: int = 2, *, affect_path: Path | None = None
    ) -> CausalProsodyAnalyzer:
        affect = None
        if affect_path is not None:
            from .affect_runtime import AffectRuntime

            affect = AffectRuntime.load(Path(affect_path))
        if path is not None:
            target = Path(path)
            if target.is_file():
                student, quantiles, _ = load_causal_student(target)
                return cls(student=student, quantiles=quantiles, max_spans=max_spans, affect=affect)
            return cls(student=None, quantiles=ProsodyQuantiles(), max_spans=max_spans, affect=affect)
        for candidate in (DEFAULT_CAUSAL_MODEL, *FALLBACK_CAUSAL_MODELS):
            if candidate.is_file():
                student, quantiles, _ = load_causal_student(candidate)
                return cls(student=student, quantiles=quantiles, max_spans=max_spans, affect=affect)
        return cls(student=None, quantiles=ProsodyQuantiles(), max_spans=max_spans, affect=affect)

    def reset(self) -> None:
        self.state = CausalAcousticState()

    def analyze(
        self,
        audio16: np.ndarray,
        transcript: str,
        words: Sequence[tuple[str, float, float]] | None = None,
        *,
        affect_stream: AffectStream | None = None,
    ) -> TurnProsody:
        import time

        started = time.perf_counter()
        if affect_stream is not None and affect_stream.runtime is not self.affect:
            raise ValueError("Affect stream belongs to another encoder")
        if self.affect is not None:
            affect_stream = (affect_stream or self.affect.stream()).complete(audio16)
        frames, aux, _ = extract_causal_frames(audio16, self.state)
        event_probs = None
        hidden_ticks = None
        overlap_probs = None
        pred = None
        if self.student is not None and len(frames) >= STEPS:
            pred = self.student.predict_events(frames)
            event_probs = pred["event_probs"]
            hidden_ticks = pred["hidden"]
            overlap_probs = pred.get("overlap_probs")

        word_list = list(words or [])
        if not word_list and transcript.strip():
            # Fallback word timing over active speech span (trims dead leading/trailing silence causally)
            tokens = transcript.strip().split()
            dur = max(FRAME_S, len(audio16) / RATE)
            start_s, end_s = 0.0, dur
            if len(aux["db"]) >= 4:
                peak_db = float(np.max(aux["db"]))
                active = np.flatnonzero(aux["db"] >= max(peak_db - 26.0, -52.0))
                if active.size >= 3:
                    start_s = float(active[0] * FRAME_S)
                    end_s = min(dur, float((active[-1] + 1) * FRAME_S))
            span_dur = max(FRAME_S, end_s - start_s)
            step = span_dur / max(1, len(tokens))
            word_list = [(tok, start_s + i * step, start_s + (i + 1) * step) for i, tok in enumerate(tokens)]

        # Select 1-2 highest-salience spans: final clause (always) + strongest internal hesitation/pause span
        spans: list[SpanCue] = []
        n_words = len(word_list)
        if n_words > 0:
            # Update speaker baseline speaking rate ONLY using past turns (read baseline before updating!)
            prior_sps = self.state.speaker_sps_ema
            # Split into clauses on >= 0.35s internal gaps
            clauses: list[tuple[int, int]] = []
            c_start = 0
            for idx in range(1, n_words):
                if word_list[idx][1] - word_list[idx - 1][2] >= 0.35:
                    clauses.append((c_start, idx))
                    c_start = idx
            clauses.append((c_start, n_words))

            # Analyze final clause (cap to last 4 words for tight focus)
            fa, fb = clauses[-1]
            fa = max(fa, fb - 4)
            final_cue = _analyze_span(
                word_list, (fa, fb), aux, event_probs, prior_sps, self.quantiles, self.student, hidden_ticks, overlap_probs, affect_stream
            )

            # Optional earlier salient clause if hesitation/filler is high
            earlier_best: SpanCue | None = None
            for ca, cb in clauses[:-1]:
                cue = _analyze_span(
                    word_list, (max(ca, cb - 4), cb), aux, event_probs, prior_sps, self.quantiles, self.student, hidden_ticks, overlap_probs, affect_stream
                )
                if cue.evidence != "missing" and (cue.hesitation_score >= 0.50 or cue.filler_likely or cue.cutoff_likely):
                    if earlier_best is None or cue.hesitation_score > earlier_best.hesitation_score:
                        earlier_best = cue

            if earlier_best is not None and self.max_spans >= 2:
                spans = [earlier_best, final_cue]
            else:
                spans = [final_cue]

            # Update past-only speaker speaking rate baseline AFTER analyzing this turn
            turn_dur = max(0.15, float(word_list[-1][2]) - float(word_list[0][1]))
            turn_syl = sum(_approx_syllables(w) for w, _, _ in word_list)
            turn_sps = float(np.clip(turn_syl / turn_dur, 1.8, 8.5))
            alpha = 0.35 if self.state.speaker_sps_seen < 3 else 0.15
            self.state.speaker_sps_ema = (1.0 - alpha) * self.state.speaker_sps_ema + alpha * turn_sps
            self.state.speaker_sps_seen += 1

        urgency_score = 0.0
        ranking_logits: dict[str, float] = {}
        if self.student is not None and self.student.ranking_head is not None and pred is not None and hidden_ticks is not None and len(hidden_ticks) > 0:
            summary, mean_tick = extract_ranking_summary(frames, aux, self.student, pred, self.quantiles)
            h_base, u_base, has_hist = get_speaker_ranking_baseline(self.state, tick_dim=hidden_ticks.shape[1])
            rank_out = self.student.predict_ranking_turn(hidden_ticks, summary, h_base, u_base, has_hist)
            if spans and spans[-1].evidence == "good":
                update_speaker_ranking_baseline(self.state, mean_tick, summary)
            if rank_out is not None:
                if affect_stream is not None:
                    rank_out = affect_stream.ranking(rank_out)
                ranking_logits = {
                    "hesitation": rank_out["hesitation_logit"],
                    "urgency": rank_out["urgency_logit"],
                }
                if spans and spans[-1].evidence == "good":
                    final_span = spans[-1]
                    final_span.ranking_active = True
                    final_span.hesitation_score = rank_out["hesitation_score"]
                    final_span.urgency_score = rank_out["urgency_score"]
                    final_span.hesitation_likely = rank_out["hesitation_score"] >= self.quantiles.ranking_hesitation_high_thr
                    final_span.urgency_likely = rank_out["urgency_score"] >= self.quantiles.ranking_urgency_high_thr
                    urgency_score = rank_out["urgency_score"]
        formatted = format_cue_suffix(transcript, spans, max_spans=self.max_spans)
        style = style_directive_from_cues(spans)
        hes = spans[-1].hesitation_score if spans and spans[-1].ranking_active else max((s.hesitation_score for s in spans), default=0.0)
        act = max((s.activation_score for s in spans), default=0.0)
        ev = style.evidence
        if ev != "good":
            hes = 0.0
            urgency_score = 0.0
        units = affect_stream.align(words or ()) if affect_stream is not None else None
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return TurnProsody(
            transcript=transcript,
            spans=spans,
            formatted=formatted,
            style=style,
            hesitation_score=hes,
            activation_score=act,
            evidence=ev,
            elapsed_ms=elapsed_ms,
            urgency_score=urgency_score,
            ranking_logits=ranking_logits,
            acoustic_units=units,
        )

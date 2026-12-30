from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

TICK_SECONDS = 0.08
CHUNK_SCALARS = 4


@dataclass
class ChunkOutput:
    embeddings: Tensor
    valid_chunks: Tensor
    boundary_probs: Tensor
    boundaries: Tensor
    chunk_spans: list[list[tuple[int, int]]]
    ratio_loss: Tensor


@dataclass
class UniformChunkState:
    sum_h: Tensor
    sum_energy: Tensor
    sum_snr: Tensor
    count: int
    start_tick: int
    total_ticks: int
    first_h: Tensor | None = None
    last_h: Tensor | None = None
    first_energy: Tensor | None = None
    last_energy: Tensor | None = None
    prior_sum_h: Tensor | None = None
    prior_chunks: int = 0


@dataclass
class HNetRouterState:
    prev_k: Tensor | None
    sum_h: Tensor | None
    sum_energy: Tensor | None
    sum_snr: Tensor | None
    count: Tensor | None
    run_len: int
    start_tick: int
    total_ticks: int


def _pack_chunk_vector(
    mean_h: Tensor, end_tick: int, count: Tensor, mean_energy: Tensor, mean_snr: Tensor
) -> Tensor:
    elapsed = torch.full_like(mean_energy, end_tick * TICK_SECONDS)
    duration = count.to(dtype=mean_h.dtype) * TICK_SECONDS
    scalars = torch.stack((elapsed, duration, mean_energy, mean_snr), dim=-1).to(dtype=mean_h.dtype)
    return torch.cat((mean_h, scalars), dim=-1)


def _pad_chunk_lists(
    chunks_per_item: list[list[Tensor]], width: int, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    batch = len(chunks_per_item)
    max_chunks = max((len(c) for c in chunks_per_item), default=0)
    if max_chunks == 0:
        return (
            torch.zeros((batch, 0, width + CHUNK_SCALARS), device=device, dtype=dtype),
            torch.zeros((batch, 0), device=device, dtype=torch.bool),
        )
    out = torch.zeros((batch, max_chunks, width + CHUNK_SCALARS), device=device, dtype=dtype)
    valid = torch.zeros((batch, max_chunks), device=device, dtype=torch.bool)
    for b, items in enumerate(chunks_per_item):
        if items:
            stacked = torch.stack(items, dim=0)
            out[b, : len(items)] = stacked
            valid[b, : len(items)] = True
    return out, valid


def cartesia_ratio_loss(
    probs: Tensor,
    boundaries: Tensor,
    valid_ticks: Tensor,
    target_ratio: float = 4.0,
) -> Tensor:
    if target_ratio <= 1.0:
        raise ValueError("target_ratio must be greater than 1.0")
    mask = valid_ticks.clone()
    if mask.size(1) > 0:
        mask[:, 0] = False
    denom = mask.float().sum().clamp_min(1.0)
    f_rate = (boundaries.float() * mask.float()).sum() / denom
    g_rate = (probs.float() * mask.float()).sum() / denom
    n = float(target_ratio)
    return (n / (n - 1.0)) * ((n - 1.0) * f_rate * g_rate + (1.0 - f_rate) * (1.0 - g_rate))


class UniformTickChunker(nn.Module):
    def __init__(self, width: int, stride: int = 4, *, include_contour: bool = False):
        super().__init__()
        if width < 1 or stride < 1:
            raise ValueError("width and stride must be positive")
        self.width = int(width)
        self.stride = int(stride)
        self.include_contour = bool(include_contour)
        self.out_dim = (
            (3 * self.width + CHUNK_SCALARS + 1) if self.include_contour else (self.width + CHUNK_SCALARS)
        )

    def pack(
        self,
        hidden: Tensor,
        valid_ticks: Tensor | None = None,
        energy: Tensor | None = None,
        snr: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        batch, ticks, width = hidden.shape
        if width != self.width:
            raise ValueError(f"Expected hidden width {self.width}, got {width}")
        for field in (valid_ticks, energy, snr):
            if field is not None and field.shape != (batch, ticks):
                raise ValueError("Expected one scalar for each tick")
        valid = (
            hidden.new_ones((batch, ticks), dtype=torch.bool)
            if valid_ticks is None
            else valid_ticks.to(device=hidden.device, dtype=torch.bool)
        )
        if valid_ticks is not None and torch.any(valid[:, 1:] & ~valid[:, :-1]):
            raise ValueError("Each tick mask must be a contiguous prefix")
        size = self.stride
        pad = -ticks % size
        groups = (ticks + pad) // size
        levels = hidden.new_zeros((batch, ticks)) if energy is None else energy.to(hidden)
        quality = hidden.new_ones((batch, ticks)) if snr is None else snr.to(hidden)
        values = torch.cat((hidden, levels[..., None], quality[..., None]), dim=-1)
        values = values.masked_fill(~valid[..., None], 0)
        values = F.pad(values, (0, 0, 0, pad)).reshape(batch, groups, size, width + 2)
        counts = F.pad(valid, (0, pad)).reshape(batch, groups, size).sum(2)
        active = counts > 0
        means = values.sum(2) / counts.clamp_min(1).to(hidden.dtype)[..., None]
        timing = torch.stack((counts.cumsum(1), counts), dim=-1) * TICK_SECONDS
        timing = timing.masked_fill(~active[..., None], 0).to(hidden.dtype)
        if not self.include_contour:
            return torch.cat((means[..., :width], timing, means[..., width:]), dim=-1), active

        mean_h = means[..., :width]
        first_v = values[:, :, 0, : width + 1]
        last_idx = (counts - 1).clamp_min(0)[..., None, None].expand(batch, groups, 1, width + 1)
        last_v = values[..., : width + 1].gather(2, last_idx).squeeze(2)
        delta_v = (last_v - first_v).masked_fill(~active[..., None], 0)
        delta_h = delta_v[..., :width]
        delta_e = delta_v[..., width : width + 1]

        active_h = mean_h.masked_fill(~active[..., None], 0)
        prev_sum_h = active_h.cumsum(1) - active_h
        prev_chunks = active.long().cumsum(1) - active.long()
        prev_mean_h = prev_sum_h / prev_chunks.clamp_min(1).to(hidden.dtype)[..., None]
        innov_h = torch.where(prev_chunks[..., None] > 0, mean_h - prev_mean_h, torch.zeros_like(mean_h))
        innov_h = innov_h.masked_fill(~active[..., None], 0)
        return (
            torch.cat(
                (
                    mean_h,
                    delta_h,
                    innov_h,
                    timing,
                    means[..., width : width + 1],
                    delta_e,
                    means[..., width + 1 :],
                ),
                dim=-1,
            ),
            active,
        )

    def forward(
        self,
        hidden: Tensor,
        valid_ticks: Tensor | None = None,
        energy: Tensor | None = None,
        snr: Tensor | None = None,
    ) -> ChunkOutput:
        packed, mask = self.pack(hidden, valid_ticks, energy, snr)
        batch, ticks, _ = hidden.shape
        lengths = [ticks] * batch if valid_ticks is None else valid_ticks.bool().sum(1).tolist()
        spans = [
            [(start, min(start + self.stride, length)) for start in range(0, length, self.stride)]
            for length in lengths
        ]
        limit = max(map(len, spans), default=0)
        bounds = hidden.new_zeros((batch, ticks), dtype=torch.bool)
        bounds[:, :: self.stride] = mask
        return ChunkOutput(
            embeddings=packed[:, :limit],
            valid_chunks=mask[:, :limit],
            boundary_probs=bounds.to(hidden.dtype),
            boundaries=bounds,
            chunk_spans=spans,
            ratio_loss=hidden.new_zeros(()),
        )

    def _pack_stream_chunk(
        self,
        sum_h: Tensor,
        sum_e: Tensor,
        sum_s: Tensor,
        count: int,
        total_ticks: int,
        first_h: Tensor,
        last_h: Tensor,
        first_e: Tensor,
        last_e: Tensor,
        prior_sum_h: Tensor | None,
        prior_chunks: int,
    ) -> tuple[Tensor, Tensor]:
        c_t = sum_h.new_tensor(float(count))
        mean_h = sum_h / c_t
        mean_e = sum_e / c_t
        mean_s = sum_s / c_t
        if not self.include_contour:
            return _pack_chunk_vector(mean_h, total_ticks, c_t, mean_e, mean_s), mean_h
        delta_h = last_h - first_h
        delta_e = last_e - first_e
        if prior_chunks > 0 and prior_sum_h is not None:
            innov_h = mean_h - (prior_sum_h / float(prior_chunks))
        else:
            innov_h = torch.zeros_like(mean_h)
        elapsed = torch.full_like(mean_e, total_ticks * TICK_SECONDS)
        duration = c_t.to(dtype=mean_h.dtype) * TICK_SECONDS
        scalars = torch.stack((elapsed, duration, mean_e, delta_e, mean_s), dim=-1).to(dtype=mean_h.dtype)
        return torch.cat((mean_h, delta_h, innov_h, scalars), dim=-1), mean_h

    def step(
        self,
        h_tick: Tensor,
        energy_tick: Tensor | None = None,
        snr_tick: Tensor | None = None,
        state: UniformChunkState | None = None,
    ) -> tuple[Tensor | None, tuple[int, int] | None, UniformChunkState]:
        e_val = (
            h_tick.new_zeros(())
            if energy_tick is None
            else energy_tick.to(device=h_tick.device, dtype=h_tick.dtype)
        )
        s_val = (
            h_tick.new_ones(()) if snr_tick is None else snr_tick.to(device=h_tick.device, dtype=h_tick.dtype)
        )
        if state is None or state.count == 0:
            sum_h = h_tick
            sum_e = e_val
            sum_s = s_val
            count = 1
            start_tick = 0 if state is None else state.start_tick
            total_ticks = 1 if state is None else state.total_ticks + 1
            first_h = h_tick
            first_e = e_val
            prior_sum_h = None if state is None else state.prior_sum_h
            prior_chunks = 0 if state is None else state.prior_chunks
        else:
            sum_h = state.sum_h + h_tick
            sum_e = state.sum_energy + e_val
            sum_s = state.sum_snr + s_val
            count = state.count + 1
            start_tick = state.start_tick
            total_ticks = state.total_ticks + 1
            first_h = h_tick if state.first_h is None else state.first_h
            first_e = e_val if state.first_energy is None else state.first_energy
            prior_sum_h = state.prior_sum_h
            prior_chunks = state.prior_chunks

        if count == self.stride:
            chunk, mean_h = self._pack_stream_chunk(
                sum_h,
                sum_e,
                sum_s,
                count,
                total_ticks,
                first_h,
                h_tick,
                first_e,
                e_val,
                prior_sum_h,
                prior_chunks,
            )
            span = (start_tick, total_ticks)
            next_prior_sum = mean_h if prior_sum_h is None else (prior_sum_h + mean_h)
            next_state = UniformChunkState(
                sum_h=torch.zeros_like(h_tick),
                sum_energy=h_tick.new_zeros(()),
                sum_snr=h_tick.new_zeros(()),
                count=0,
                start_tick=total_ticks,
                total_ticks=total_ticks,
                prior_sum_h=next_prior_sum,
                prior_chunks=prior_chunks + 1,
            )
            return chunk, span, next_state

        return (
            None,
            None,
            UniformChunkState(
                sum_h=sum_h,
                sum_energy=sum_e,
                sum_snr=sum_s,
                count=count,
                start_tick=start_tick,
                total_ticks=total_ticks,
                first_h=first_h,
                last_h=h_tick,
                first_energy=first_e,
                last_energy=e_val,
                prior_sum_h=prior_sum_h,
                prior_chunks=prior_chunks,
            ),
        )

    def flush(self, state: UniformChunkState | None) -> tuple[Tensor | None, tuple[int, int] | None]:
        if state is None or state.count == 0:
            return None, None
        first_h = state.sum_h if state.first_h is None else state.first_h
        last_h = state.sum_h if state.last_h is None else state.last_h
        first_e = state.sum_energy if state.first_energy is None else state.first_energy
        last_e = state.sum_energy if state.last_energy is None else state.last_energy
        chunk, _ = self._pack_stream_chunk(
            state.sum_h,
            state.sum_energy,
            state.sum_snr,
            state.count,
            state.total_ticks,
            first_h,
            last_h,
            first_e,
            last_e,
            state.prior_sum_h,
            state.prior_chunks,
        )
        return chunk, (state.start_tick, state.total_ticks)


class CausalAudioRouter(nn.Module):
    def __init__(
        self,
        width: int,
        proj_dim: int | None = None,
        target_ratio: float = 4.0,
        max_chunk_ticks: int = 12,
        init_scale: float = 8.0,
        init_threshold: float = 0.15,
    ):
        super().__init__()
        if width < 1 or max_chunk_ticks < 1:
            raise ValueError("width and max_chunk_ticks must be positive")
        dim = int(proj_dim or width)
        self.width = int(width)
        self.out_dim = self.width + CHUNK_SCALARS
        self.target_ratio = float(target_ratio)
        self.max_chunk_ticks = int(max_chunk_ticks)
        self.q_proj = nn.Linear(self.width, dim, bias=False)
        self.k_proj = nn.Linear(self.width, dim, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(float(init_scale)).log())
        self.threshold = nn.Parameter(torch.tensor(float(init_threshold)))
        if dim == self.width:
            nn.init.eye_(self.q_proj.weight)
            nn.init.eye_(self.k_proj.weight)

    def boundary_probabilities(self, hidden: Tensor) -> Tensor:
        b, t, _ = hidden.shape
        q = F.normalize(self.q_proj(hidden), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(hidden), dim=-1, eps=1e-6)
        probs = hidden.new_ones((b, t))
        if t > 1:
            cos_sim = (q[:, 1:] * k[:, :-1]).sum(dim=-1).clamp(-1.0, 1.0)
            change = 0.5 * (1.0 - cos_sim)
            scale = self.log_scale.exp().clamp(0.5, 40.0)
            probs[:, 1:] = torch.sigmoid(scale * (change - self.threshold))
        return probs

    def forward(
        self,
        hidden: Tensor,
        valid_ticks: Tensor | None = None,
        energy: Tensor | None = None,
        snr: Tensor | None = None,
    ) -> ChunkOutput:
        b, t, d = hidden.shape
        if d != self.width:
            raise ValueError(f"Expected hidden width {self.width}, got {d}")
        device, dtype = hidden.device, hidden.dtype
        valid = (
            torch.ones((b, t), device=device, dtype=torch.bool) if valid_ticks is None else valid_ticks.bool()
        )
        e_in = (
            torch.zeros((b, t), device=device, dtype=dtype)
            if energy is None
            else energy.to(device=device, dtype=dtype)
        )
        s_in = (
            torch.ones((b, t), device=device, dtype=dtype)
            if snr is None
            else snr.to(device=device, dtype=dtype)
        )

        probs = self.boundary_probabilities(hidden)
        bounds = torch.zeros((b, t), device=device, dtype=torch.bool)
        chunks_per_item: list[list[Tensor]] = []
        spans_per_item: list[list[tuple[int, int]]] = []

        for i in range(b):
            length = int(valid[i].sum().item())
            item_chunks: list[Tensor] = []
            item_spans: list[tuple[int, int]] = []
            if length == 0:
                chunks_per_item.append(item_chunks)
                spans_per_item.append(item_spans)
                continue

            bounds[i, 0] = True
            sum_h = hidden[i, 0]
            sum_e = e_in[i, 0]
            sum_s = s_in[i, 0]
            count = hidden.new_ones(())
            run_len = 1
            start_tick = 0

            for step_t in range(1, length):
                p_t = probs[i, step_t]
                hard_start = bool((p_t >= 0.5).item()) or (run_len >= self.max_chunk_ticks)
                if hard_start:
                    bounds[i, step_t] = True
                    item_chunks.append(
                        _pack_chunk_vector(sum_h / count, step_t, count, sum_e / count, sum_s / count)
                    )
                    item_spans.append((start_tick, step_t))
                    start_tick = step_t
                    run_len = 1
                else:
                    run_len += 1

                hard_val = hidden.new_tensor(1.0 if hard_start else 0.0)
                gate_ste = hard_val + (p_t - p_t.detach())
                keep_ste = 1.0 - gate_ste
                sum_h = keep_ste * sum_h + hidden[i, step_t]
                sum_e = keep_ste * sum_e + e_in[i, step_t]
                sum_s = keep_ste * sum_s + s_in[i, step_t]
                count = keep_ste * count + 1.0

            item_chunks.append(_pack_chunk_vector(sum_h / count, length, count, sum_e / count, sum_s / count))
            item_spans.append((start_tick, length))
            chunks_per_item.append(item_chunks)
            spans_per_item.append(item_spans)

        packed, valid_chunks = _pad_chunk_lists(chunks_per_item, self.width, device, dtype)
        loss = cartesia_ratio_loss(probs, bounds, valid, target_ratio=self.target_ratio)
        return ChunkOutput(
            embeddings=packed,
            valid_chunks=valid_chunks,
            boundary_probs=probs,
            boundaries=bounds,
            chunk_spans=spans_per_item,
            ratio_loss=loss,
        )

    def step(
        self,
        h_tick: Tensor,
        energy_tick: Tensor | None = None,
        snr_tick: Tensor | None = None,
        state: HNetRouterState | None = None,
    ) -> tuple[Tensor | None, tuple[int, int] | None, Tensor, HNetRouterState]:
        e_val = (
            h_tick.new_zeros(())
            if energy_tick is None
            else energy_tick.to(device=h_tick.device, dtype=h_tick.dtype)
        )
        s_val = (
            h_tick.new_ones(()) if snr_tick is None else snr_tick.to(device=h_tick.device, dtype=h_tick.dtype)
        )
        k_cur = F.normalize(self.k_proj(h_tick), dim=-1, eps=1e-6)

        if state is None or state.prev_k is None:
            next_state = HNetRouterState(
                prev_k=k_cur,
                sum_h=h_tick,
                sum_energy=e_val,
                sum_snr=s_val,
                count=h_tick.new_ones(()),
                run_len=1,
                start_tick=0,
                total_ticks=1,
            )
            return None, None, h_tick.new_ones(()), next_state

        q_cur = F.normalize(self.q_proj(h_tick), dim=-1, eps=1e-6)
        cos_sim = (q_cur * state.prev_k).sum(dim=-1).clamp(-1.0, 1.0)
        change = 0.5 * (1.0 - cos_sim)
        scale = self.log_scale.exp().clamp(0.5, 40.0)
        p_t = torch.sigmoid(scale * (change - self.threshold))

        hard_start = bool((p_t >= 0.5).item()) or (state.run_len >= self.max_chunk_ticks)
        emitted: Tensor | None = None
        span: tuple[int, int] | None = None
        if hard_start:
            assert state.sum_h is not None and state.count is not None
            assert state.sum_energy is not None and state.sum_snr is not None
            emitted = _pack_chunk_vector(
                state.sum_h / state.count,
                state.total_ticks,
                state.count,
                state.sum_energy / state.count,
                state.sum_snr / state.count,
            )
            span = (state.start_tick, state.total_ticks)
            start_tick = state.total_ticks
            run_len = 1
        else:
            start_tick = state.start_tick
            run_len = state.run_len + 1

        hard_val = h_tick.new_tensor(1.0 if hard_start else 0.0)
        gate_ste = hard_val + (p_t - p_t.detach())
        keep_ste = 1.0 - gate_ste
        assert state.sum_h is not None and state.count is not None
        assert state.sum_energy is not None and state.sum_snr is not None
        next_state = HNetRouterState(
            prev_k=k_cur,
            sum_h=keep_ste * state.sum_h + h_tick,
            sum_energy=keep_ste * state.sum_energy + e_val,
            sum_snr=keep_ste * state.sum_snr + s_val,
            count=keep_ste * state.count + 1.0,
            run_len=run_len,
            start_tick=start_tick,
            total_ticks=state.total_ticks + 1,
        )
        return emitted, span, p_t, next_state

    def flush(self, state: HNetRouterState | None) -> tuple[Tensor | None, tuple[int, int] | None]:
        if state is None or state.sum_h is None or state.count is None:
            return None, None
        assert state.sum_energy is not None and state.sum_snr is not None
        chunk = _pack_chunk_vector(
            state.sum_h / state.count,
            state.total_ticks,
            state.count,
            state.sum_energy / state.count,
            state.sum_snr / state.count,
        )
        return chunk, (state.start_tick, state.total_ticks)


class CausalAudioDechunker(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.width = int(width)
        self.norm = nn.LayerNorm(self.width)
        self.out = nn.Linear(self.width, self.width)

    def forward(self, chunk_out: ChunkOutput, total_ticks: int) -> Tensor:
        b = chunk_out.embeddings.size(0)
        device = chunk_out.embeddings.device
        dtype = chunk_out.embeddings.dtype
        reconstructed = torch.zeros((b, total_ticks, self.width), device=device, dtype=dtype)
        for i in range(b):
            spans = chunk_out.chunk_spans[i]
            if not spans:
                continue
            ema = chunk_out.embeddings[i, 0, : self.width]
            for m, (start, end) in enumerate(spans):
                p_m = chunk_out.boundary_probs[i, start]
                z_m = chunk_out.embeddings[i, m, : self.width]
                ema = z_m if m == 0 else p_m * z_m + (1.0 - p_m) * ema
                reconstructed[i, start:end] = ema.unsqueeze(0)
        return self.out(self.norm(reconstructed))


class CausalAudioHNet(nn.Module):
    def __init__(
        self,
        width: int,
        target_ratio: float = 4.0,
        max_chunk_ticks: int = 12,
        proj_dim: int | None = None,
    ):
        super().__init__()
        self.width = int(width)
        self.out_dim = self.width + CHUNK_SCALARS
        self.router = CausalAudioRouter(
            width=self.width,
            proj_dim=proj_dim,
            target_ratio=target_ratio,
            max_chunk_ticks=max_chunk_ticks,
        )
        self.dechunker = CausalAudioDechunker(self.width)

    def forward(
        self,
        hidden: Tensor,
        valid_ticks: Tensor | None = None,
        energy: Tensor | None = None,
        snr: Tensor | None = None,
        *,
        reconstruct: bool = False,
    ) -> tuple[ChunkOutput, Tensor | None]:
        out = self.router(hidden, valid_ticks=valid_ticks, energy=energy, snr=snr)
        recon = self.dechunker(out, hidden.size(1)) if reconstruct else None
        return out, recon

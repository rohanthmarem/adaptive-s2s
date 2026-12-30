from __future__ import annotations

import types

import torch
from torch import nn

from adaptive_s2s.audio_hnet import (
    CHUNK_SCALARS,
    TICK_SECONDS,
    CausalAudioHNet,
    CausalAudioRouter,
    UniformTickChunker,
    cartesia_ratio_loss,
)
from inkling_duplex.qwen_audio_bridge import (
    BridgeConfig,
    Qwen35AudioBridge,
    build_audio_turn_token_ids,
    build_sft_example_ids,
    inject_soft_audio_embeddings,
)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 256, dim: int = 64, layers: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=4,
            dim_feedforward=128,
            dropout=0.0,
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.config = types.SimpleNamespace(hidden_size=dim)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor):
        t = inputs_embeds.size(1)
        causal = torch.triu(torch.ones((t, t), device=inputs_embeds.device, dtype=torch.bool), diagonal=1)
        h = self.blocks(inputs_embeds, mask=causal)
        logits = self.head(h)
        shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
        shift_labels = labels[:, 1:].reshape(-1)
        loss = nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        return types.SimpleNamespace(loss=loss, logits=logits)


def test_uniform_chunker_causality_and_streaming_equivalence() -> None:
    torch.manual_seed(7)
    width = 320
    chunker = UniformTickChunker(width=width, stride=4)
    assert chunker.out_dim == width + CHUNK_SCALARS

    h = torch.randn(1, 14, width)
    e = torch.rand(1, 14)
    s = torch.rand(1, 14)
    full = chunker(h, energy=e, snr=s)
    assert full.chunk_spans == [[(0, 4), (4, 8), (8, 12), (12, 14)]]
    assert full.embeddings.shape == (1, 4, 324)
    assert abs(float(full.embeddings[0, 1, width]) - 8 * TICK_SECONDS) < 1e-6
    assert abs(float(full.embeddings[0, 3, width + 1]) - 2 * TICK_SECONDS) < 1e-6

    h_alt = h.clone()
    h_alt[:, 8:] = torch.randn_like(h_alt[:, 8:])
    alt = chunker(h_alt, energy=e, snr=s)
    assert torch.equal(full.embeddings[:, :2], alt.embeddings[:, :2])

    state = None
    streamed = []
    spans = []
    for t in range(14):
        chunk, span, state = chunker.step(h[0, t], e[0, t], s[0, t], state)
        if chunk is not None:
            streamed.append(chunk)
            spans.append(span)
    tail_chunk, tail_span = chunker.flush(state)
    assert tail_chunk is not None and tail_span is not None
    streamed.append(tail_chunk)
    spans.append(tail_span)
    assert spans == full.chunk_spans[0]
    assert torch.allclose(torch.stack(streamed, dim=0), full.embeddings[0], atol=1e-6)


def test_uniform_contour_causality_and_streaming_equivalence() -> None:
    torch.manual_seed(23)
    width = 384
    chunker = UniformTickChunker(width=width, stride=4, include_contour=True)
    assert chunker.out_dim == 3 * width + 5

    h = torch.randn(1, 14, width)
    e = torch.rand(1, 14)
    s = torch.rand(1, 14)
    full = chunker(h, energy=e, snr=s)
    assert full.embeddings.shape == (1, 4, 3 * width + 5)

    h_alt = h.clone()
    e_alt = e.clone()
    h_alt[:, 8:] = torch.randn_like(h_alt[:, 8:])
    e_alt[:, 8:] = torch.rand_like(e_alt[:, 8:])
    alt = chunker(h_alt, energy=e_alt, snr=s)
    assert torch.equal(full.embeddings[:, :2], alt.embeddings[:, :2])
    assert not torch.equal(full.embeddings[:, 2], alt.embeddings[:, 2])

    state = None
    streamed = []
    spans = []
    for t in range(h.size(1)):
        chunk, span, state = chunker.step(h[0, t], e[0, t], s[0, t], state)
        if chunk is not None:
            streamed.append(chunk)
            spans.append(span)
    tail_chunk, tail_span = chunker.flush(state)
    assert tail_chunk is not None and tail_span is not None
    streamed.append(tail_chunk)
    spans.append(tail_span)
    assert spans == full.chunk_spans[0]
    assert torch.allclose(torch.stack(streamed, dim=0), full.embeddings[0], atol=1e-5)

    bridge = Qwen35AudioBridge(
        BridgeConfig(encoder_width=width, llm_dim=64, projector_hidden=96, include_contour=True)
    )
    soft, valid, _, _ = bridge.encode_chunks(h, energy=e, snr=s)
    assert soft.shape == (1, 4, 64) and int(valid.sum().item()) == 4


def test_hnet_router_strict_causality_and_streaming_equivalence() -> None:
    torch.manual_seed(11)
    width = 320
    router = CausalAudioRouter(width=width, target_ratio=4.0, max_chunk_ticks=12)

    seg_a = torch.randn(1, 1, width).repeat(1, 6, 1) + 0.05 * torch.randn(1, 6, width)
    seg_b = torch.randn(1, 1, width).repeat(1, 5, 1) + 0.05 * torch.randn(1, 5, width)
    seg_c = torch.randn(1, 1, width).repeat(1, 7, 1) + 0.05 * torch.randn(1, 7, width)
    h = torch.cat((seg_a, seg_b, seg_c), dim=1)
    e = torch.rand(1, h.size(1))
    s = torch.rand(1, h.size(1))

    full = router(h, energy=e, snr=s)
    assert len(full.chunk_spans[0]) >= 3

    cut = 11
    h_alt = h.clone()
    h_alt[:, cut:] = torch.randn_like(h_alt[:, cut:])
    alt = router(h_alt, energy=e, snr=s)
    assert torch.equal(full.boundary_probs[:, :cut], alt.boundary_probs[:, :cut])
    assert torch.equal(full.boundaries[:, :cut], alt.boundaries[:, :cut])
    earlier = [m for m, (_, end) in enumerate(full.chunk_spans[0]) if end <= cut]
    assert earlier
    for m in earlier:
        assert full.chunk_spans[0][m] == alt.chunk_spans[0][m]
        assert torch.equal(full.embeddings[0, m], alt.embeddings[0, m])

    state = None
    streamed = []
    spans = []
    probs = []
    for t in range(h.size(1)):
        chunk, span, p_t, state = router.step(h[0, t], e[0, t], s[0, t], state)
        probs.append(p_t)
        if chunk is not None:
            streamed.append(chunk)
            spans.append(span)
    tail_chunk, tail_span = router.flush(state)
    assert tail_chunk is not None and tail_span is not None
    streamed.append(tail_chunk)
    spans.append(tail_span)

    assert spans == full.chunk_spans[0]
    assert torch.allclose(torch.stack(probs), full.boundary_probs[0], atol=1e-6)
    assert torch.allclose(torch.stack(streamed, dim=0), full.embeddings[0], atol=1e-6)


def test_hnet_router_all_skipped_and_emitted_decisions_receive_gradients_from_lm_ce_only() -> None:
    torch.manual_seed(19)
    width = 320
    lm = TinyCausalLM(vocab=128, dim=64, layers=4)
    cfg = BridgeConfig(
        encoder_width=width,
        llm_dim=64,
        projector_hidden=96,
        chunker_kind="hnet",
        hnet_target_ratio=4.0,
        hnet_max_chunk_ticks=12,
        audio_start_id=120,
        audio_pad_id=121,
        audio_end_id=122,
    )
    bridge = Qwen35AudioBridge(cfg)

    pieces = [torch.randn(1, 1, width).repeat(1, 5, 1) + 0.08 * torch.randn(1, 5, width) for _ in range(4)]
    h = torch.cat(pieces, dim=1)
    e = torch.rand(1, h.size(1))
    s = torch.rand(1, h.size(1))

    soft, valid_audio, chunk_out, _ = bridge.encode_chunks(h, energy=e, snr=s)
    chunk_out.boundary_probs.retain_grad()
    n_audio = int(valid_audio[0].sum().item())
    assert 2 <= n_audio < h.size(1)

    prompt_ids = build_audio_turn_token_ids(
        [1, 2, 3],
        [10, 11, 12],
        [13],
        n_audio,
        audio_start_id=120,
        audio_pad_id=121,
        audio_end_id=122,
    )
    full_ids, label_ids = build_sft_example_ids(prompt_ids, [20, 21, 22], stop_token_id=2)
    input_ids = torch.tensor([full_ids], dtype=torch.long)
    labels = torch.tensor([label_ids], dtype=torch.long)
    text_embeds = lm.get_input_embeddings()(input_ids)
    inputs_embeds = inject_soft_audio_embeddings(input_ids, text_embeds, soft, valid_audio, audio_pad_id=121)

    loss = lm(inputs_embeds=inputs_embeds, attention_mask=torch.ones_like(input_ids), labels=labels).loss
    loss.backward()

    prob_grad = chunk_out.boundary_probs.grad
    assert prob_grad is not None
    skipped = ~chunk_out.boundaries[0, 1:]
    emitted = chunk_out.boundaries[0, 1:]
    assert int(skipped.sum().item()) > 0
    assert int(emitted.sum().item()) > 0
    assert bool((prob_grad[0, 1:][skipped].abs() > 0).all().item())
    assert bool((prob_grad[0, 1:][emitted].abs() > 0).all().item())
    router = bridge.chunker.router
    assert router.q_proj.weight.grad is not None and float(router.q_proj.weight.grad.abs().sum()) > 0
    assert router.k_proj.weight.grad is not None and float(router.k_proj.weight.grad.abs().sum()) > 0
    assert router.log_scale.grad is not None and float(router.log_scale.grad.abs()) > 0
    assert router.threshold.grad is not None and float(router.threshold.grad.abs()) > 0


def test_hnet_dechunker_and_ratio_loss() -> None:
    torch.manual_seed(23)
    hnet = CausalAudioHNet(width=320, target_ratio=4.0, max_chunk_ticks=12)
    h = torch.randn(2, 16, 320)
    out, recon = hnet(h, reconstruct=True)
    assert recon is not None and recon.shape == (2, 16, 320)
    assert torch.isfinite(out.ratio_loss)

    valid = torch.ones((1, 21), dtype=torch.bool)
    p_target = torch.full((1, 21), 0.25)
    b_target = torch.zeros((1, 21), dtype=torch.bool)
    b_target[:, 0::4] = True
    loss_target = cartesia_ratio_loss(p_target, b_target, valid, target_ratio=4.0)
    loss_all = cartesia_ratio_loss(
        torch.ones((1, 21)), torch.ones((1, 21), dtype=torch.bool), valid, target_ratio=4.0
    )
    assert float(loss_target) < float(loss_all)

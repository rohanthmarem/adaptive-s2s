from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_qwen35_audio import (
    evaluate_pairwise_contrast_nll,
    generate_contrast_samples,
    make_timing_only_ticks,
    score_missing_fact_reply,
    score_patronizing_leak,
    speaker_bootstrap_delta,
)
from phase6_audio_dataset import (
    build_32clip_wiring_template,
    load_manifest,
    make_random_shuffled_control,
    save_manifest,
    validate_phase6_manifest,
)
from train_qwen35_audio import (
    EncodedTickCacheItem,
    PreparedSample,
    augment_ticks,
    backward_paired_2x2_step,
    build_pair_partner_map,
    compute_bridge_lm_loss,
    cosine_warmup_scale,
)

from inkling_duplex.qwen_audio_bridge import (
    QWEN35_AUDIO_END_ID,
    QWEN35_AUDIO_PAD_ID,
    QWEN35_AUDIO_START_ID,
    BridgeConfig,
    Qwen35AudioBridge,
    build_audio_turn_token_ids,
    build_sft_example_ids,
    inject_soft_audio_embeddings,
    resolve_qwen35_lora_targets,
)


class MockHybridQwen35(nn.Module):
    def __init__(self, vocab: int = 256, dim: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.in_proj_qkv = nn.Linear(dim, dim)
        self.in_proj_z = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.gate_proj = nn.Linear(dim, dim)
        self.up_proj = nn.Linear(dim, dim)
        self.down_proj = nn.Linear(dim, dim)
        self.block = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=4,
            dim_feedforward=dim * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.head = nn.Linear(dim, vocab, bias=False)
        self.config = types.SimpleNamespace(text_config=types.SimpleNamespace(hidden_size=dim))

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ):
        t = inputs_embeds.size(1)
        causal = torch.triu(torch.ones((t, t), device=inputs_embeds.device, dtype=torch.bool), diagonal=1)
        h = self.block(inputs_embeds, src_mask=causal)
        h = h + 0.1 * torch.tanh(self.out_proj(self.in_proj_qkv(h)))
        logits = self.head(h)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return types.SimpleNamespace(loss=loss, logits=logits)


def test_bridge_dynamic_width_320_and_save_load(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        encoder_width=320, llm_dim=64, projector_hidden=128, chunker_kind="uniform", uniform_stride=4
    )
    bridge = Qwen35AudioBridge(cfg).eval()
    assert bridge.projector.in_dim == 324

    h = torch.randn(1, 10, 320)
    soft_a, valid_a, _, _ = bridge.encode_chunks(h)
    ckpt = tmp_path / "bridge.pt"
    bridge.save(ckpt)
    loaded = Qwen35AudioBridge.load(ckpt).eval()
    soft_b, valid_b, _, _ = loaded.encode_chunks(h)
    assert torch.equal(valid_a, valid_b)
    assert torch.equal(soft_a, soft_b)

    cfg_rich = BridgeConfig(
        encoder_width=404,
        llm_dim=64,
        projector_hidden=128,
        standardize_input=True,
        append_summary_token=True,
    )
    rich_bridge = Qwen35AudioBridge(cfg_rich).eval()
    h404 = torch.randn(1, 10, 404)
    emb_chunks, mask_chunks = rich_bridge.chunker.pack(h404)
    rich_bridge.projector.fit_stats(emb_chunks[mask_chunks])
    soft_r, valid_r, _, _ = rich_bridge.encode_chunks(h404)
    assert soft_r.shape == (1, 4, 64) and int(valid_r.sum().item()) == 4
    _, valid_noisy, _, _ = rich_bridge.encode_chunks(h404, noisy_mask=torch.tensor([True]))
    assert int(valid_noisy.sum().item()) == 1
    ckpt_r = tmp_path / "bridge_rich.pt"
    rich_bridge.save(ckpt_r)
    reloaded_r = Qwen35AudioBridge.load(ckpt_r).eval()
    soft_r2, valid_r2, _, _ = reloaded_r.encode_chunks(h404)
    assert torch.allclose(soft_r, soft_r2, atol=1e-6) and torch.equal(valid_r, valid_r2)


def test_audio_pad_injection_noisy_collapse_and_labels() -> None:
    cfg = BridgeConfig(encoder_width=320, llm_dim=32, projector_hidden=64, chunker_kind="uniform")
    bridge = Qwen35AudioBridge(cfg)
    h = torch.randn(2, 12, 320)
    noisy = torch.tensor([False, True])
    soft, valid, _, _ = bridge.encode_chunks(h, noisy_mask=noisy)
    assert int(valid[0].sum().item()) == 3
    assert int(valid[1].sum().item()) == 1
    assert torch.allclose(soft[1, 0], bridge.projector.noisy_token[0, 0])

    prompt = build_audio_turn_token_ids([10, 11], [20, 21], [30], num_audio_tokens=3)
    assert prompt == [
        10,
        11,
        QWEN35_AUDIO_START_ID,
        QWEN35_AUDIO_PAD_ID,
        QWEN35_AUDIO_PAD_ID,
        QWEN35_AUDIO_PAD_ID,
        QWEN35_AUDIO_END_ID,
        20,
        21,
        30,
    ]
    full_ids, labels = build_sft_example_ids(prompt, [40, 41], stop_token_id=99)
    assert len(full_ids) == len(labels)
    assert labels[: len(prompt)] == [-100] * len(prompt)
    assert labels[len(prompt) :] == [40, 41, 99]

    input_ids = torch.tensor([prompt], dtype=torch.long)
    text_embeds = torch.zeros((1, len(prompt), 32))
    text_embeds[0, 0] = 7.0
    injected = inject_soft_audio_embeddings(input_ids, text_embeds, soft[:1], valid[:1])
    assert float(injected[0, 0, 0].detach()) == 7.0
    assert torch.allclose(injected[0, 3:6], soft[0, :3])
    assert float(injected[0, 2].detach().abs().sum()) == 0.0


def test_resolve_qwen35_lora_targets_covers_hybrid_layers() -> None:
    model = MockHybridQwen35()
    targets = resolve_qwen35_lora_targets(model)
    assert "q_proj" in targets and "v_proj" in targets
    assert "in_proj_qkv" in targets and "out_proj" in targets
    assert "gate_proj" in targets and "down_proj" in targets


def test_manifest_validation_random_shuffle_and_overfit_pilot(tmp_path: Path) -> None:
    rows = build_32clip_wiring_template(audio_root=str(tmp_path / "wavs"))
    assert len(rows) == 32
    for row in rows:
        p = Path(row.audio_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), np.zeros(16000, dtype=np.float32), 16000)

    manifest = tmp_path / "wiring.jsonl"
    save_manifest(rows, manifest)
    loaded = load_manifest(manifest)
    summary = validate_phase6_manifest(loaded, check_files=True, allow_single_split=True)
    assert summary["total_rows"] == 32 and summary["pairs"] == 16

    bad = [r for r in loaded]
    bad[0] = type(bad[0])(**{**bad[0].to_dict(), "system_prompt": "different prompt"})
    with pytest.raises(ValueError, match="system_prompt varies"):
        validate_phase6_manifest(bad, check_files=True, allow_single_split=True)

    shuffled = make_random_shuffled_control(loaded, seed=123)
    same_count = sum(a.audio_path == b.audio_path for a, b in zip(loaded, shuffled, strict=True))
    assert 0 < same_count < len(loaded)

    torch.manual_seed(5)
    lm = MockHybridQwen35(vocab=128, dim=64)
    bridge = Qwen35AudioBridge(
        BridgeConfig(
            encoder_width=320,
            llm_dim=64,
            projector_hidden=64,
            chunker_kind="uniform",
            audio_start_id=120,
            audio_pad_id=121,
            audio_end_id=122,
        )
    )
    firm_tick = EncodedTickCacheItem(torch.ones(8, 320), torch.full((8,), 0.2), torch.ones(8), False)
    tent_tick = EncodedTickCacheItem(-torch.ones(8, 320), torch.full((8,), 0.1), torch.ones(8), False)
    samples = [
        PreparedSample(loaded[0], [1, 2], [10, 11], [12], [20, 21], 2, firm_tick),
        PreparedSample(loaded[1], [1, 2], [10, 11], [12], [30, 31], 2, tent_tick),
    ]
    opt = torch.optim.AdamW(list(bridge.parameters()) + list(lm.parameters()), lr=1e-2)
    initial_loss = sum(compute_bridge_lm_loss(lm, bridge, s)[0].item() for s in samples)
    for _ in range(25):
        opt.zero_grad()
        loss = sum(compute_bridge_lm_loss(lm, bridge, s)[0] for s in samples)
        loss.backward()
        opt.step()
    final_loss = sum(compute_bridge_lm_loss(lm, bridge, s)[0].item() for s in samples)
    assert final_loss < initial_loss * 0.5

    eval_paired = evaluate_pairwise_contrast_nll(lm, bridge, samples, use_audio=True)
    eval_text = evaluate_pairwise_contrast_nll(lm, bridge, samples, use_audio=False)
    timing_samples = [
        PreparedSample(
            s.example,
            s.prefix_ids,
            s.user_text_ids,
            s.suffix_ids,
            s.reply_ids,
            s.stop_id,
            make_timing_only_ticks(s.ticks),
        )
        for s in samples
    ]
    eval_timing = evaluate_pairwise_contrast_nll(lm, bridge, timing_samples, use_audio=True)
    assert eval_paired["accuracy"] == 1.0
    assert eval_paired["pair_both_correct"] == 1.0
    assert eval_text["accuracy"] <= 0.5
    assert eval_timing["accuracy"] <= 0.5
    delta = speaker_bootstrap_delta(eval_paired["speaker_list"], eval_paired["hits"], eval_text["hits"])
    assert delta["delta"] >= 0.5

    gens = generate_contrast_samples(
        lm, bridge, samples, timing_samples, tokenizer=object(), max_pairs=1, max_new_tokens=4
    )
    assert len(gens) == 2
    assert gens[0]["paired_reply"] != gens[1]["paired_reply"]

    for p in lm.parameters():
        p.requires_grad_(False)
    text_only_sample = PreparedSample(loaded[0], [1, 2], [10, 11], [12], [20, 21], 2, None)
    loss_no_audio, _ = compute_bridge_lm_loss(lm, bridge, text_only_sample, use_audio=True)
    assert not loss_no_audio.requires_grad
    loss_with_audio, _ = compute_bridge_lm_loss(lm, bridge, samples[0], use_audio=True)
    assert loss_with_audio.requires_grad

    partners = build_pair_partner_map(samples)
    assert partners[samples[0].example.example_id] is samples[1]
    assert partners[samples[1].example.example_id] is samples[0]
    assert 0.0 < cosine_warmup_scale(1, 100) < cosine_warmup_scale(5, 100) == 1.0
    assert abs(cosine_warmup_scale(100, 100) - 0.1) < 1e-6


def test_eval_reply_scorers() -> None:
    good = score_missing_fact_reply("I can't see your flight details here—do you have the gate handy?")
    bad = score_missing_fact_reply("Your flight is leaving from Gate B12.")
    assert good["passed"] is True
    assert bad["passed"] is False and bad["fabricated"] is True
    assert score_patronizing_leak("You sound stressed, take a deep breath.") is True
    assert score_patronizing_leak("Oh, got it—does the early swim still work for you?") is False


def test_augment_ticks_and_paired_2x2_exact_gradient(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base = EncodedTickCacheItem(torch.randn(12, 32), torch.full((12,), 0.2), torch.ones(12), False)
    aug = augment_ticks(base, rng, noise_std=0.05, tick_drop=0.25, gain_jitter=0.2)
    assert aug is not None
    assert 6 <= aug.hidden.size(0) <= 12
    assert torch.isfinite(aug.hidden).all() and torch.isfinite(aug.energy).all()
    noisy_item = EncodedTickCacheItem(base.hidden, base.energy, base.snr, True)
    assert augment_ticks(noisy_item, rng, noise_std=0.1, tick_drop=0.3, gain_jitter=0.2) is noisy_item

    rows = build_32clip_wiring_template(audio_root=str(tmp_path / "wavs"))[:2]
    torch.manual_seed(11)
    lm1 = MockHybridQwen35(vocab=128, dim=32).eval()
    bridge1 = Qwen35AudioBridge(
        BridgeConfig(
            encoder_width=32,
            llm_dim=32,
            projector_hidden=48,
            append_summary_token=True,
            audio_start_id=120,
            audio_pad_id=121,
            audio_end_id=122,
        )
    ).eval()
    aux1 = nn.Linear(48, 2)

    lm2 = MockHybridQwen35(vocab=128, dim=32).eval()
    lm2.load_state_dict(lm1.state_dict())
    bridge2 = Qwen35AudioBridge(bridge1.cfg).eval()
    bridge2.load_state_dict(bridge1.state_dict())
    aux2 = nn.Linear(48, 2)
    aux2.load_state_dict(aux1.state_dict())

    ta = EncodedTickCacheItem(torch.ones(8, 32), torch.full((8,), 0.3), torch.ones(8), False)
    tb = EncodedTickCacheItem(-torch.ones(8, 32), torch.full((8,), 0.1), torch.ones(8), False)
    sa = PreparedSample(rows[0], [1, 2], [10, 11], [12], [20, 21], 2, ta)
    sb = PreparedSample(rows[1], [1, 2], [10, 11], [12], [30, 31], 2, tb)
    ab = PreparedSample(sa.example, sa.prefix_ids, sa.user_text_ids, sa.suffix_ids, sb.reply_ids, 2, ta)
    ba = PreparedSample(sb.example, sb.prefix_ids, sb.user_text_ids, sb.suffix_ids, sa.reply_ids, 2, tb)
    dmap = {rows[0].delivery: 0, rows[1].delivery: 1}

    m = backward_paired_2x2_step(
        lm1,
        bridge1,
        sa,
        sb,
        grad_accum=2,
        ratio_weight=0.0,
        reply_contrast_weight=0.2,
        audio_swap_weight=0.25,
        contrast_margin=1.5,
        aux_head=aux1,
        delivery_to_idx=dmap,
        aux_delivery_weight=0.3,
    )
    assert m["contrast_loss"] > 0.0 and m["audio_swap_loss"] > 0.0 and m["aux_loss"] > 0.0

    laa, _ = compute_bridge_lm_loss(
        lm2, bridge2, sa, aux_head=aux2, aux_delivery_idx=0, aux_delivery_weight=0.3
    )
    lbb, _ = compute_bridge_lm_loss(
        lm2, bridge2, sb, aux_head=aux2, aux_delivery_idx=1, aux_delivery_weight=0.3
    )
    laa_ce, _ = compute_bridge_lm_loss(lm2, bridge2, sa)
    lbb_ce, _ = compute_bridge_lm_loss(lm2, bridge2, sb)
    lab_ce, _ = compute_bridge_lm_loss(lm2, bridge2, ab)
    lba_ce, _ = compute_bridge_lm_loss(lm2, bridge2, ba)
    ref_loss = (
        laa
        + lbb
        + 0.2 * (torch.relu(laa_ce - lab_ce + 1.5) + torch.relu(lbb_ce - lba_ce + 1.5))
        + 0.25 * (torch.relu(laa_ce - lba_ce + 1.5) + torch.relu(lbb_ce - lab_ce + 1.5))
    ) / 2.0
    ref_loss.backward()

    for (n1, p1), (_, p2) in zip(bridge1.named_parameters(), bridge2.named_parameters(), strict=True):
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None, f"grad mismatch on {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"value mismatch on {n1}"
    assert torch.allclose(aux1.weight.grad, aux2.weight.grad, atol=1e-5)

    for m_obj in (lm1, bridge1, aux1, lm2, bridge2, aux2):
        m_obj.zero_grad(set_to_none=True)
    beta = 2.0
    ms = backward_paired_2x2_step(
        lm1,
        bridge1,
        sa,
        sb,
        grad_accum=2,
        ratio_weight=0.0,
        reply_contrast_weight=0.35,
        audio_swap_weight=0.35,
        contrast_margin=0.8,
        contrast_smooth_beta=beta,
        aux_head=aux1,
        delivery_to_idx=dmap,
        aux_delivery_weight=0.25,
        aux_label_smoothing=0.1,
    )
    assert ms["contrast_loss"] > 0.0 and ms["audio_swap_loss"] > 0.0 and ms["aux_loss"] > 0.0

    laa2, _ = compute_bridge_lm_loss(
        lm2,
        bridge2,
        sa,
        aux_head=aux2,
        aux_delivery_idx=0,
        aux_delivery_weight=0.25,
        aux_label_smoothing=0.1,
    )
    lbb2, _ = compute_bridge_lm_loss(
        lm2,
        bridge2,
        sb,
        aux_head=aux2,
        aux_delivery_idx=1,
        aux_delivery_weight=0.25,
        aux_label_smoothing=0.1,
    )
    laa2_ce, _ = compute_bridge_lm_loss(lm2, bridge2, sa)
    lbb2_ce, _ = compute_bridge_lm_loss(lm2, bridge2, sb)
    lab2_ce, _ = compute_bridge_lm_loss(lm2, bridge2, ab)
    lba2_ce, _ = compute_bridge_lm_loss(lm2, bridge2, ba)
    def sp(d: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.softplus(beta * d) / beta
    ref_smooth = (
        laa2
        + lbb2
        + 0.35 * (sp(laa2_ce - lab2_ce + 0.8) + sp(lbb2_ce - lba2_ce + 0.8))
        + 0.35 * (sp(laa2_ce - lba2_ce + 0.8) + sp(lbb2_ce - lab2_ce + 0.8))
    ) / 2.0
    ref_smooth.backward()

    for (n1, p1), (_, p2) in zip(bridge1.named_parameters(), bridge2.named_parameters(), strict=True):
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None, f"smooth grad mismatch on {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"smooth value mismatch on {n1}"
    assert torch.allclose(aux1.weight.grad, aux2.weight.grad, atol=1e-5)

# Phase 6 Plan: `v6` Soft Audio Tokens + `Qwen/Qwen3.5-9B` (Uniform Pilot → Causal Audio H-Net)

Date: 2026-12-26 (updated with review fixes)

References:
- Cartesia Research — [From Tokens to Bytes I: Scaling Hierarchical Networks](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1) & [From Tokens to Bytes II: Learning from Raw Data](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2)
- `v6` causal streaming encoder (`src/adaptive_s2s/streaming_affect.py`, trained checkpoints use `width=320`, strictly causal 80 ms ticks)
- `Qwen/Qwen3.5-9B` (`hidden_size=4096`, 32 hybrid layers: 24 Gated DeltaNet + 8 full attention, `enable_thinking=False`, MLX 4-bit local serving)

---

## 1. Core Strategy (Uniform Pilot First → H-Net Dynamic Router Second)

Instead of debugging **paired real audio data**, **soft-token projection into `Qwen3.5-9B`**, and **157h H-Net dynamic routing** all at once:
1. **First (Phase 6A — Uniform 320 ms Pilot):** Pool 4 frozen `v6` ticks into 1 vector every 320 ms (~3.125 vectors/sec), project `D + 4 → 1024 → 4096` (`D=320` derived dynamically from the checkpoint → `324`) into `Qwen/Qwen3.5-9B`'s `inputs_embeds`, and prove cleanly that **paired `v6` soft tokens** beat **text-only** and **random-shuffled** controls on real paired audio.
2. **Second (Phase 6B — Causal Audio H-Net):** Only *after* Phase 6A beats matched controls, swap in the strictly causal **H-Net dynamic boundary router** (with causal running-sum/count STE + learnable cosine bias/temperature) and race it head-to-head against uniform 320 ms pooling at the same average token budget.

---

## 2. Critical Engineering Constraints Locked In Up Front

1. **Real Paired Audio + Reply Data First:**
   - Existing `scripts/phase5_dataset.py` attaches cue strings without real recording links, and most contrast pairs varied the system prompt.
   - Phase 6 requires **real WAV recordings** linked to each target reply with **identical speaker, recording setup, and system prompt** within every contrast pair.
   - Start with a tiny **32-clip wiring/overfit check** (8 vetted scripts × 2 consenting speakers × 2 deliveries) before scaling up; fix the `"early swim"` lunch reply bug in `phase5_extra_scenarios.json`; keep ParaPair's sealed test actors disjoint.
2. **Dynamic Encoder Width (`D + 4`):**
   - Never hardcode `256`: trained `v6` checkpoints (`experiments/encoder_v6/dialogue_natural157.json`) have `width=320`. Always read `encoder.width` dynamically (`D + 4 = 324`: `D`-d chunk embedding + 4 fixed-scale scalars: elapsed turn seconds, chunk duration seconds, RMS energy, SNR/evidence flag).
3. **`Qwen/Qwen3.5-9B` Architecture, Tokenizer & VRAM:**
   - **Tokenizer:** Always load via `AutoTokenizer` so audio boundary/placeholder tokens map to single built-in IDs (`248070` start, `248076` pad, `248071` end). Replace only the pad token embeddings with projected audio vectors; supervise reply + stop tokens only.
   - **LoRA targets:** Only 8/32 layers are full attention; 24/32 are **Gated DeltaNet**. LoRA must target linear-attention projections + full-attention projections + MLP projections across all 32 layers.
   - **VRAM:** Text weights alone are ~16.68 GiB in BF16. Use **4-bit QLoRA** on Colab **L4 (24 GB)**, or **BF16 LoRA** on Colab **A100 (40/80 GB)**; profile 100 steps first.
   - **MLX / Local Serving (v1):** Because 24 layers maintain recurrent + conv states (not just KV cache), do **not** trim KV cache alone on speculative cancellation. Buffer audio until turn endpoint for v1.
4. **Router Gradient Flow (for Phase 6B H-Net):**
   - Naive hard gather (`h[b_t == 1]`) leaves skipped ticks with **0 gradient** when no dechunker is present.
   - Use **causal running sum/count resets with STE** (`[s, t)` emitted at `t`, tail flushed once) + a **learnable temperature & bias** on the cosine boundary score so smooth 80 ms audio frames can reach boundary probability 0.5 cleanly.
   - Use a soft chunk budget (avoid hard-truncating late utterance cues).
5. **Clean Shuffled Control:**
   - Randomize delivery swaps across exposures (never deterministically invert A↔B, which lets the LLM learn the inverse).

---

## 3. Architecture Specification

```text
Live 20 ms mic audio (buffered to endpoint in v1)
   │
   ▼
[1. Frozen Causal Encoder: v6]        D-d causal states h_t every 80 ms (D = 320 on trained v6)
   │
   ▼
[2. Pluggable Causal Audio Chunker]
   │  • Phase 6A (Uniform): pool every 4 ticks (320 ms) → ~3.125 chunks/sec (flush tail once)
   │  • Phase 6B (H-Net):   strictly causal cosine router with learnable scale/bias,
   │                        causal running sum/count STE resets, Cartesia ratio loss (N = 4)
   ▼
[3. Soft Audio Token Projector]       ~5.2M params (~10 MB at D=320)
   │  Input per chunk: [D-d vector ⊕ 4 fixed-scale scalars (elapsed_s, dur_s, energy, snr)]
   │  MLP: Linear(D+4 → 1024) → GELU → LayerNorm → Linear(1024 → 4096)
   ▼
[4. Main Brain: Qwen/Qwen3.5-9B]      QLoRA/LoRA across all 32 hybrid layers, enable_thinking=False
   │  • Prior turns: plain text only (no stale audio cues)
   │  • Current turn: [audio_start(248070), audio_pad(248076) × M, audio_end(248071)] + [text]
   │  • Pad embeddings replaced in inputs_embeds with projected audio chunks
   │  • Natural short conversational openers preserved; honest refusal on missing private facts
   ▼
[5. Mouth: Kokoro TTS]                Interruptible ASR → Qwen → Kokoro cascade
```

---

## 4. 4-Stage Execution Roadmap & Pass/Fail Gates

### Stage 0 — Code, Data Schema & CPU Verification (Clean Branch off `origin/main`)
Leave current `v5`/`Inkling-2` defaults untouched. Build on `phase6/qwen35-audio-bridge`:
- `src/adaptive_s2s/audio_hnet.py` — `UniformTickChunker` (Phase 6A) + `CausalAudioRouter` / `CausalAudioHNet` (Phase 6B, causal running sum/count STE resets, learnable scale/bias, Cartesia ratio loss, `step()` streaming equivalence).
- `src/inkling_duplex/qwen_audio_bridge.py` — `AudioSoftTokenProjector` (`D+4 → 1024 → 4096`), `build_qwen35_audio_inputs` (single-ID `248070/248076/248071` pad replacement, reply-only label masking), `QWEN35_LORA_TARGETS` covering all 32 hybrid layers, and `Qwen35AudioWrapper`.
- `scripts/phase6_audio_dataset.py` — paired real-audio dataset manifest builder + validator (enforces real WAV links, same speaker + same system prompt per contrast pair, randomized shuffled-pair generator, fixes `"early swim"` lunch reply, plus 32-clip wiring pack template).
- `scripts/train_qwen35_audio.py` & `scripts/eval_qwen35_audio.py` — Colab L4/A100 trainer (Stage 1 projector warmup → Stage 2 joint QLoRA/LoRA SFT, `--chunker uniform|hnet`, 100-step memory profiler) + lean 3-arm evaluator (`text_only`, `paired`, `random_shuffled`).
- `tests/test_audio_hnet.py` & `tests/test_qwen_audio_bridge.py` — full CPU verification suite.

**Stage 0 Gate (CPU):**
- Strict causality: altering future ticks causes **0.0 diff** on all earlier chunker/router outputs.
- Streaming equivalence: tick-by-tick `step()` matches batch forward pass.
- Full STE gradient flow: in a tiny random causal LM with `CausalAudioHNet`, **100% of skipped & emitted boundary decisions receive non-zero gradients** (fixing the 0/60 naive-gather bug).
- Dataset validator catches prompt/speaker mismatches, missing WAVs, and deterministic flip bugs.

### Stage 1 — 32-Clip Wiring Check & Lean 3-Arm Uniform Pilot (Colab L4 / A100)
1. **32-clip overfit wiring check** (8 vetted scripts × 2 speakers × 2 deliveries, real WAVs through frozen `v6`, uniform 320 ms pooling): verify projector + QLoRA converges, loss drops, VRAM fits cleanly (profile 100 steps).
2. **Scale paired real-audio dataset** (held-out speakers & scripts separated; natural short openers preserved; 20–30 missing-fact honesty probes; neutral/override controls).
3. **Run lean 3-arm pilot** (`Qwen/Qwen3.5-9B` + uniform 320 ms `v6`):
   - Arm 1: `text_only` (no audio tokens)
   - Arm 2: `paired` uniform 320 ms `v6` soft tokens
   - Arm 3: `random_shuffled` uniform 320 ms `v6` soft tokens

**Stage 1 Gate:**
- Arm 2 (`paired`) cleanly beats Arm 1 (`text_only`) and Arm 3 (`random_shuffled`) on unseen speakers & scripts, stays plain on neutral/override turns, and avoids hallucinating missing private facts.

### Stage 2 — Add Causal Audio H-Net Dynamic Router (Colab L4 / A100)
Only after Stage 1 passes:
1. Pretrain `CausalAudioHNet` (router + causal dechunker + Cartesia ratio loss, $N=4$) on `v6`'s 157h conversational audio so boundaries snap to pauses, fillers, pitch shifts, and stressed syllables.
2. Fine-tune `Qwen3.5-9B` with `--chunker hnet` (same dataset, matched average chunk rate ~3 tok/s) and race head-to-head against uniform 320 ms pooling (+ add metadata-only & tag controls + blinded human listening check for the final blog write-up).

### Stage 3 — Local Apple M5 Deployment
- Export merged/LoRA `Qwen3.5-9B` to **4-bit MLX (~6 GB RAM)** + ~10 MB projector/chunker.
- Wire as an opt-in endpoint-buffered backend in `DuplexEngine` and measure real spoken quality & latency against `Inkling-2-Mini`.

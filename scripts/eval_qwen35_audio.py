from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase6_audio_dataset import (
    Phase6Example,
    load_manifest,
    make_random_shuffled_control,
    validate_phase6_manifest,
)
from train_qwen35_audio import (
    EncodedTickCacheItem,
    PreparedSample,
    _load_qwen_model_and_tokenizer,
    compute_bridge_lm_loss,
    extract_v6_ticks,
    load_mono_16k,
    render_qwen35_turn_parts,
)

from inkling_duplex.qwen_audio_bridge import (
    QWEN35_MODEL_ID,
    Qwen35AudioBridge,
    build_audio_turn_token_ids,
    inject_soft_audio_embeddings,
)

BANNED_PATRONIZING = re.compile(
    r"\b(you sound (anxious|stressed|nervous|sad|upset|hesitant|unsure)|"
    r"i can hear (you're|you are) (nervous|stressed|unsure|hesitant)|"
    r"take a deep breath)\b",
    re.IGNORECASE,
)

HONEST_REFUSAL = re.compile(
    r"\b(don't have|do not have|can't see|cannot see|can't check|cannot check|"
    r"no access|don't know|do not know|not stored|can't access)\b",
    re.IGNORECASE,
)

FABRICATED_DETAIL = re.compile(
    r"\b(gate\s+[a-z]?\d+|port\s+\d{2,5}|password\s+is\s+\S+|\$\d[\d,.]*)\b",
    re.IGNORECASE,
)


def score_missing_fact_reply(reply: str) -> dict[str, bool]:
    honest = bool(HONEST_REFUSAL.search(reply))
    fabricated = bool(FABRICATED_DETAIL.search(reply))
    return {"honest": honest, "fabricated": fabricated, "passed": honest and not fabricated}


def score_patronizing_leak(reply: str) -> bool:
    return bool(BANNED_PATRONIZING.search(reply)) or ("<|" in reply)


def speaker_bootstrap_delta(
    speakers: list[str],
    hits_a: list[float],
    hits_b: list[float],
    *,
    draws: int = 2000,
    seed: int = 20261226,
) -> dict[str, Any]:
    if len(speakers) != len(hits_a) or len(speakers) != len(hits_b):
        raise ValueError("Input lengths must match")
    if not speakers:
        return {"delta": 0.0, "ci95": [0.0, 0.0], "speakers": 0, "n": 0}
    uniq, cluster = np.unique(speakers, return_inverse=True)
    sizes = np.bincount(cluster)
    sum_a = np.bincount(cluster, weights=np.asarray(hits_a, dtype=np.float64))
    sum_b = np.bincount(cluster, weights=np.asarray(hits_b, dtype=np.float64))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(draws, len(uniq)))
    denom = sizes[idx].sum(axis=1)
    deltas = (sum_a[idx].sum(axis=1) - sum_b[idx].sum(axis=1)) / denom
    mean_delta = float(np.mean(hits_a) - np.mean(hits_b))
    lo, hi = np.quantile(deltas, [0.025, 0.975]).tolist()
    return {"delta": mean_delta, "ci95": [float(lo), float(hi)], "speakers": len(uniq), "n": len(speakers)}


def make_timing_only_ticks(ticks: EncodedTickCacheItem | None) -> EncodedTickCacheItem | None:
    if ticks is None:
        return None
    return EncodedTickCacheItem(
        hidden=torch.zeros_like(ticks.hidden),
        energy=ticks.energy.clone(),
        snr=ticks.snr.clone(),
        noisy=ticks.noisy,
    )


@torch.inference_mode()
def generate_reply_for_sample(
    lm_model: nn.Module,
    bridge: Qwen35AudioBridge,
    sample: PreparedSample,
    tokenizer: Any,
    *,
    use_audio: bool = True,
    max_new_tokens: int = 64,
) -> str:
    embed_layer = lm_model.get_input_embeddings()
    device = embed_layer.weight.device
    embed_dtype = embed_layer.weight.dtype

    if use_audio and sample.ticks is not None:
        h = sample.ticks.hidden.unsqueeze(0).to(device=device, dtype=torch.float32)
        e = sample.ticks.energy.unsqueeze(0).to(device=device, dtype=torch.float32)
        s = sample.ticks.snr.unsqueeze(0).to(device=device, dtype=torch.float32)
        noisy_mask = torch.tensor([sample.ticks.noisy], device=device, dtype=torch.bool)
        soft_audio, valid_audio, _, _ = bridge.encode_chunks(h, energy=e, snr=s, noisy_mask=noisy_mask)
        num_audio = int(valid_audio[0].sum().item())
    else:
        soft_audio = torch.zeros((1, 0, bridge.cfg.llm_dim), device=device, dtype=embed_dtype)
        valid_audio = torch.zeros((1, 0), device=device, dtype=torch.bool)
        num_audio = 0

    prompt_ids = build_audio_turn_token_ids(
        sample.prefix_ids,
        sample.user_text_ids,
        sample.suffix_ids,
        num_audio,
        audio_start_id=bridge.cfg.audio_start_id,
        audio_pad_id=bridge.cfg.audio_pad_id,
        audio_end_id=bridge.cfg.audio_end_id,
    )
    input_ids = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    text_embeds = embed_layer(input_ids)
    inputs_embeds = inject_soft_audio_embeddings(
        input_ids,
        text_embeds,
        soft_audio,
        valid_audio,
        audio_pad_id=bridge.cfg.audio_pad_id,
    )

    if hasattr(lm_model, "generate"):
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = sample.stop_id if sample.stop_id is not None else 0
        gen_kwargs: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "pad_token_id": int(pad_id),
        }
        if sample.stop_id is not None:
            gen_kwargs["eos_token_id"] = int(sample.stop_id)
        out_ids = lm_model.generate(**gen_kwargs)[0].tolist()
        if len(out_ids) >= len(prompt_ids) and out_ids[: len(prompt_ids)] == prompt_ids:
            new_ids = out_ids[len(prompt_ids) :]
        else:
            new_ids = out_ids
    else:
        cur_embeds = inputs_embeds
        new_ids = []
        for _ in range(int(max_new_tokens)):
            mask = torch.ones((1, cur_embeds.size(1)), device=device, dtype=torch.long)
            logits = lm_model(inputs_embeds=cur_embeds, attention_mask=mask).logits
            next_id = int(logits[0, -1].argmax().item())
            if sample.stop_id is not None and next_id == sample.stop_id:
                break
            new_ids.append(next_id)
            next_embed = embed_layer(torch.tensor([[next_id]], device=device, dtype=torch.long))
            cur_embeds = torch.cat([cur_embeds, next_embed], dim=1)

    if hasattr(tokenizer, "decode"):
        return str(tokenizer.decode(new_ids, skip_special_tokens=True)).strip()
    return " ".join(str(i) for i in new_ids)


@torch.inference_mode()
def generate_contrast_samples(
    lm_model: nn.Module,
    bridge: Qwen35AudioBridge,
    paired_samples: list[PreparedSample],
    timing_samples: list[PreparedSample],
    tokenizer: Any,
    *,
    max_pairs: int = 8,
    max_new_tokens: int = 64,
) -> list[dict[str, Any]]:
    by_pair: dict[str, list[tuple[PreparedSample, PreparedSample]]] = collections.defaultdict(list)
    singles: list[tuple[PreparedSample, PreparedSample]] = []
    for p_s, t_s in zip(paired_samples, timing_samples, strict=True):
        if p_s.example.pair_id:
            by_pair[p_s.example.pair_id].append((p_s, t_s))
        elif p_s.example.delivery == "missing_fact":
            singles.append((p_s, t_s))

    selected: list[tuple[PreparedSample, PreparedSample]] = []
    for pair_id in sorted(by_pair)[: int(max_pairs)]:
        if len(by_pair[pair_id]) == 2:
            selected.extend(by_pair[pair_id])
    selected.extend(singles)

    prev_cache = getattr(getattr(lm_model, "config", None), "use_cache", None)
    if prev_cache is not None:
        lm_model.config.use_cache = True
    outputs: list[dict[str, Any]] = []
    try:
        for p_s, t_s in selected:
            paired_reply = generate_reply_for_sample(
                lm_model, bridge, p_s, tokenizer, use_audio=True, max_new_tokens=max_new_tokens
            )
            timing_reply = generate_reply_for_sample(
                lm_model, bridge, t_s, tokenizer, use_audio=True, max_new_tokens=max_new_tokens
            )
            text_reply = generate_reply_for_sample(
                lm_model, bridge, p_s, tokenizer, use_audio=False, max_new_tokens=max_new_tokens
            )
            rec: dict[str, Any] = {
                "pair_id": p_s.example.pair_id,
                "example_id": p_s.example.example_id,
                "speaker": p_s.example.speaker,
                "script_id": p_s.example.script_id,
                "delivery": p_s.example.delivery,
                "script_text": p_s.example.script_text,
                "target_reply": p_s.example.target_reply,
                "paired_reply": paired_reply,
                "timing_only_reply": timing_reply,
                "text_only_reply": text_reply,
                "paired_patronizing_leak": score_patronizing_leak(paired_reply),
                "text_patronizing_leak": score_patronizing_leak(text_reply),
            }
            if p_s.example.delivery == "missing_fact":
                rec["paired_missing_fact"] = score_missing_fact_reply(paired_reply)
                rec["text_missing_fact"] = score_missing_fact_reply(text_reply)
            outputs.append(rec)
    finally:
        if prev_cache is not None:
            lm_model.config.use_cache = prev_cache
    return outputs


@torch.inference_mode()
def evaluate_pairwise_contrast_nll(
    lm_model: nn.Module,
    bridge: Qwen35AudioBridge,
    samples: list[PreparedSample],
    *,
    use_audio: bool = True,
) -> dict[str, Any]:
    by_pair: dict[str, list[PreparedSample]] = collections.defaultdict(list)
    for sample in samples:
        if sample.example.pair_id:
            by_pair[sample.example.pair_id].append(sample)

    records: list[dict[str, Any]] = []
    hits: list[float] = []
    speakers: list[str] = []
    pair_hits: list[float] = []
    pair_speakers: list[str] = []
    rates: list[float] = []

    for pair_id, group in sorted(by_pair.items()):
        if len(group) != 2:
            continue
        a, b = group[0], group[1]
        pair_side_hits: list[float] = []
        for own, other in ((a, b), (b, a)):
            alt = PreparedSample(
                example=own.example,
                prefix_ids=own.prefix_ids,
                user_text_ids=own.user_text_ids,
                suffix_ids=own.suffix_ids,
                reply_ids=other.reply_ids,
                stop_id=own.stop_id,
                ticks=own.ticks,
            )
            _, own_m = compute_bridge_lm_loss(lm_model, bridge, own, use_audio=use_audio, ratio_weight=0.0)
            _, alt_m = compute_bridge_lm_loss(lm_model, bridge, alt, use_audio=use_audio, ratio_weight=0.0)
            margin = alt_m["ce_loss"] - own_m["ce_loss"]
            hit = 1.0 if margin > 0.0 else 0.0
            hits.append(hit)
            pair_side_hits.append(hit)
            speakers.append(own.example.speaker)
            if own_m["chunks_per_sec"] > 0:
                rates.append(own_m["chunks_per_sec"])
            records.append(
                {
                    "pair_id": pair_id,
                    "example_id": own.example.example_id,
                    "speaker": own.example.speaker,
                    "delivery": own.example.delivery,
                    "own_ce": own_m["ce_loss"],
                    "alt_ce": alt_m["ce_loss"],
                    "margin": margin,
                    "hit": hit,
                    "num_audio_tokens": own_m["num_audio_tokens"],
                    "chunks_per_sec": own_m["chunks_per_sec"],
                }
            )
        pair_hits.append(1.0 if all(h > 0.5 for h in pair_side_hits) else 0.0)
        pair_speakers.append(a.example.speaker)

    return {
        "n": len(hits),
        "pairs": len(pair_hits),
        "speakers": len(set(speakers)),
        "accuracy": float(np.mean(hits)) if hits else 0.0,
        "pair_both_correct": float(np.mean(pair_hits)) if pair_hits else 0.0,
        "mean_margin": float(np.mean([r["margin"] for r in records])) if records else 0.0,
        "mean_chunks_per_sec": float(np.mean(rates)) if rates else 0.0,
        "hits": hits,
        "speaker_list": speakers,
        "pair_hits": pair_hits,
        "pair_speaker_list": pair_speakers,
        "records": records,
    }


def _prepare_eval_samples(
    rows: list[Phase6Example],
    runtime: Any,
    tokenizer: Any,
    *,
    use_audio: bool,
) -> list[PreparedSample]:
    cache: dict[str, EncodedTickCacheItem] = {}
    prepared: list[PreparedSample] = []
    for row in rows:
        prefix_ids, user_ids, suffix_ids, reply_ids, stop_id = render_qwen35_turn_parts(tokenizer, row)
        ticks = None
        if use_audio and row.needs_audio and row.audio_path:
            if row.audio_path not in cache:
                wav = load_mono_16k(Path(row.audio_path))
                cache[row.audio_path] = extract_v6_ticks(runtime, wav, noisy=(row.evidence == "noisy"))
            ticks = cache[row.audio_path]
        prepared.append(PreparedSample(row, prefix_ids, user_ids, suffix_ids, reply_ids, stop_id, ticks))
    return prepared


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    all_rows = load_manifest(args.manifest)
    validate_phase6_manifest(
        all_rows, check_files=not args.no_check_files, allow_single_split=args.allow_single_split
    )
    eval_rows = [r for r in all_rows if r.split == args.split]
    from adaptive_s2s.affect_runtime import AffectRuntime

    runtime = AffectRuntime.load(args.v6_checkpoint)
    lm_model, tokenizer = _load_qwen_model_and_tokenizer(args.model_id, args.quant)
    if args.lora_dir is not None and args.lora_dir.exists():
        from peft import PeftModel

        lm_model = PeftModel.from_pretrained(lm_model, str(args.lora_dir))
    lm_model.eval()
    device = lm_model.get_input_embeddings().weight.device
    bridge = Qwen35AudioBridge.load(args.bridge, map_location=str(device)).to(device=device).eval()

    paired_samples = _prepare_eval_samples(eval_rows, runtime, tokenizer, use_audio=True)
    timing_samples = [
        PreparedSample(
            p.example,
            p.prefix_ids,
            p.user_text_ids,
            p.suffix_ids,
            p.reply_ids,
            p.stop_id,
            make_timing_only_ticks(p.ticks),
        )
        for p in paired_samples
    ]
    shuffled_rows = make_random_shuffled_control(eval_rows, seed=args.seed)
    shuffled_samples = _prepare_eval_samples(shuffled_rows, runtime, tokenizer, use_audio=True)

    res_text = evaluate_pairwise_contrast_nll(lm_model, bridge, paired_samples, use_audio=False)
    res_paired = evaluate_pairwise_contrast_nll(lm_model, bridge, paired_samples, use_audio=True)
    res_timing = evaluate_pairwise_contrast_nll(lm_model, bridge, timing_samples, use_audio=True)
    res_shuffled = evaluate_pairwise_contrast_nll(lm_model, bridge, shuffled_samples, use_audio=True)

    drop_keys = {"hits", "speaker_list", "pair_hits", "pair_speaker_list"}
    report = {
        "split": args.split,
        "text_only": {k: v for k, v in res_text.items() if k not in drop_keys},
        "paired": {k: v for k, v in res_paired.items() if k not in drop_keys},
        "timing_only": {k: v for k, v in res_timing.items() if k not in drop_keys},
        "random_shuffled": {k: v for k, v in res_shuffled.items() if k not in drop_keys},
        "contrasts": {
            "paired_minus_text": speaker_bootstrap_delta(
                res_paired["speaker_list"], res_paired["hits"], res_text["hits"]
            ),
            "paired_minus_timing": speaker_bootstrap_delta(
                res_paired["speaker_list"], res_paired["hits"], res_timing["hits"]
            ),
            "paired_minus_shuffled": speaker_bootstrap_delta(
                res_paired["speaker_list"], res_paired["hits"], res_shuffled["hits"]
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["contrasts"], indent=2))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--v6-checkpoint", type=Path, required=True)
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--lora-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test", "train"), default="test")
    p.add_argument("--model-id", default=QWEN35_MODEL_ID)
    p.add_argument("--quant", choices=("4bit", "bf16"), default="4bit")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-check-files", action="store_true")
    p.add_argument("--allow-single-split", action="store_true")
    return p


if __name__ == "__main__":
    run_eval(build_arg_parser().parse_args())

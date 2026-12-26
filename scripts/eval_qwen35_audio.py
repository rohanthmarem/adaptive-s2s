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
    rates: list[float] = []

    for pair_id, group in sorted(by_pair.items()):
        if len(group) != 2:
            continue
        a, b = group[0], group[1]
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

    return {
        "n": len(hits),
        "speakers": len(set(speakers)),
        "accuracy": float(np.mean(hits)) if hits else 0.0,
        "mean_margin": float(np.mean([r["margin"] for r in records])) if records else 0.0,
        "mean_chunks_per_sec": float(np.mean(rates)) if rates else 0.0,
        "hits": hits,
        "speaker_list": speakers,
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
    shuffled_rows = make_random_shuffled_control(eval_rows, seed=args.seed)
    shuffled_samples = _prepare_eval_samples(shuffled_rows, runtime, tokenizer, use_audio=True)

    res_text = evaluate_pairwise_contrast_nll(lm_model, bridge, paired_samples, use_audio=False)
    res_paired = evaluate_pairwise_contrast_nll(lm_model, bridge, paired_samples, use_audio=True)
    res_shuffled = evaluate_pairwise_contrast_nll(lm_model, bridge, shuffled_samples, use_audio=True)

    report = {
        "split": args.split,
        "text_only": {k: v for k, v in res_text.items() if k not in {"hits", "speaker_list"}},
        "paired": {k: v for k, v in res_paired.items() if k not in {"hits", "speaker_list"}},
        "random_shuffled": {k: v for k, v in res_shuffled.items() if k not in {"hits", "speaker_list"}},
        "contrasts": {
            "paired_minus_text": speaker_bootstrap_delta(
                res_paired["speaker_list"], res_paired["hits"], res_text["hits"]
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

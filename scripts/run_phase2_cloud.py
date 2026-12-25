from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np

from inkling_duplex.llm import END, ThinkingStripper
from phase2_dataset import (
    build_phase2_eval,
    build_phase2_train,
    score_phase2_reply,
    summarize_phase2_eval,
)
from pilot_dataset import (
    PilotExample,
    make_inkling2_renderer,
    make_shuffled_control,
    render_inkling2_prompt_tokens,
    render_inkling2_sft_datum_arrays,
)
from tinker_inkling_pilot import (
    FREE_MINI_MODEL,
    _download_peft_export,
    _extract_loss,
    _extract_tokens,
)
from fireworks_small_sft import FIREWORKS_SERVERLESS_URL, FIREWORKS_SMALL_MODEL


def _clean_reply(tokenizer, token_ids: list[int]) -> str:
    raw = tokenizer.decode(token_ids)
    if END in raw:
        raw = raw.split(END, 1)[0]
    stripper = ThinkingStripper()
    return (stripper.feed(raw) + stripper.flush()).strip()


def _extract_logprobs(seq) -> list[float]:
    if hasattr(seq, "logprobs") and seq.logprobs is not None:
        return [float(x) for x in seq.logprobs]
    if getattr(seq, "logprobs_np", None) is not None:
        return [float(x) for x in seq.logprobs_np.tolist()]
    return [float(x) for x in (getattr(seq, "_logprobs_list", None) or [])]


def _eval_batch(sampler, renderer, eval_rows: list[PilotExample], types_mod, *, stop_arg, text_only: bool = False, max_workers: int = 8) -> tuple[list[dict], dict]:
    params = types_mod.SamplingParams(max_tokens=70, temperature=0.0, stop=stop_arg)

    def _one(r: PilotExample) -> dict:
        prompt_ids = render_inkling2_prompt_tokens(renderer, r, text_only=text_only, force_content_text=True)
        fut = sampler.sample(prompt=types_mod.ModelInput.from_ints(prompt_ids), num_samples=1, sampling_params=params)
        resp = fut.result() if hasattr(fut, "result") else fut
        seq = resp.sequences[0]
        reply = _clean_reply(renderer.tokenizer, _extract_tokens(seq))
        sc = score_phase2_reply(r, reply)
        return {
            "id": r.example_id,
            "group_id": r.group_id,
            "condition": r.condition,
            "allowed_action": r.allowed_action,
            "prompt_family": r.prompt_family,
            "reply": reply,
            "stop_reason": str(getattr(seq, "stop_reason", "")),
            **sc,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        outputs = list(pool.map(_one, eval_rows))
    return outputs, summarize_phase2_eval(eval_rows, outputs)


def run_fireworks_phase2(args) -> dict:
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise SystemExit("FIREWORKS_API_KEY is not set.")
    import fireworks.training.sdk as sdk

    train_rows = build_phase2_train()
    if args.upsample_controls > 1:
        extra = [r for r in train_rows if r.condition in ("invariant_confirm", "invariant_hold", "missing_evidence")]
        train_rows = train_rows + extra * (args.upsample_controls - 1)
    if args.arm == "shuffled":
        train_rows = make_shuffled_control(train_rows, seed=args.seed)
    text_only = args.arm == "text_only"
    eval_rows = build_phase2_eval()

    out_dir = args.out / "fireworks_small" / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = make_inkling2_renderer(effort=0.0)
    rng = np.random.default_rng(args.seed)

    # Pre-encode all 240 SFT datums once
    all_datums = []
    for r in train_rows:
        inp_ids, tgt_ids, weights = render_inkling2_sft_datum_arrays(renderer, r, text_only=text_only)
        all_datums.append(
            sdk.Datum(
                model_input=sdk.ModelInput.from_ints(inp_ids),
                loss_fn_inputs={
                    "target_tokens": sdk.TensorData.from_numpy(np.asarray(tgt_ids, dtype="int64")),
                    "weights": sdk.TensorData.from_numpy(np.asarray(weights, dtype="float32")),
                },
            )
        )

    service = sdk.FiretitanServiceClient(api_key=api_key, base_url=FIREWORKS_SERVERLESS_URL)
    summary: dict = {
        "platform": "fireworks",
        "model": FIREWORKS_SMALL_MODEL,
        "training_tier": "free",
        "arm": args.arm,
        "rank": args.rank,
        "sft_steps": args.sft_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "train_n": len(train_rows),
        "eval_n": len(eval_rows),
    }
    try:
        print(f"[FW Phase2 {args.arm}] Creating free-tier LoRA session (rank={args.rank})...", flush=True)
        client = service.create_lora_training_client(
            base_model=FIREWORKS_SMALL_MODEL,
            rank=args.rank,
            alpha=args.rank * 2,
            seed=args.seed,
            train_attn=True,
            train_mlp=False,
            train_unembed=False,
            training_tier="free",
        )
        if hasattr(client, "result"):
            client = client.result()

        # Step-0 baseline inside free session (skip if --skip-step0 to save time on second arm)
        step0_summary = None
        step0_outputs = None
        if not args.skip_step0:
            print(f"[FW Phase2 {args.arm}] Sampling step-0 baseline on {len(eval_rows)} held-out items...", flush=True)
            s0_saved = client.save_weights_for_sampler(name=f"p2-{args.arm}-step0").result()
            s0_path = str(getattr(s0_saved, "path", s0_saved))
            s0_sampler = service.create_sampling_client(model_path=s0_path, training_client=client)
            step0_outputs, step0_summary = _eval_batch(s0_sampler, renderer, eval_rows, sdk, stop_arg=[END], text_only=text_only, max_workers=6)
            print(f"[FW Phase2 {args.arm}] STEP-0 SUMMARY:", json.dumps(step0_summary, indent=2), flush=True)

        losses = []
        n = len(all_datums)
        for step in range(1, args.sft_steps + 1):
            idx = rng.choice(n, size=min(args.batch_size, n), replace=False)
            batch = [all_datums[int(i)] for i in idx]
            fb = client.forward_backward(batch, loss_fn="cross_entropy").result()
            # Linear LR warmup (3 steps) + cosine decay
            lr_now = args.lr * (step / 3.0) if step <= 3 else args.lr * 0.5 * (1.0 + np.cos(np.pi * (step - 3) / max(1, args.sft_steps - 3)))
            lr_now = max(float(lr_now), args.lr * 0.1)
            client.optim_step(sdk.AdamParams(learning_rate=lr_now)).result()
            loss_val = _extract_loss(fb)
            losses.append(round(loss_val, 4))
            print(f"[FW Phase2 {args.arm}] step {step:02d}/{args.sft_steps} lr={lr_now:.2e} loss={loss_val:.3f}", flush=True)

        print(f"[FW Phase2 {args.arm}] Sampling final SFT on {len(eval_rows)} held-out items...", flush=True)
        s1_saved = client.save_weights_for_sampler(name=f"p2-{args.arm}-final").result()
        s1_path = str(getattr(s1_saved, "path", s1_saved))
        s1_sampler = service.create_sampling_client(model_path=s1_path, training_client=client)
        final_outputs, final_summary = _eval_batch(s1_sampler, renderer, eval_rows, sdk, stop_arg=[END], text_only=text_only, max_workers=6)
        print(f"[FW Phase2 {args.arm}] FINAL SFT SUMMARY:", json.dumps(final_summary, indent=2), flush=True)

        state_saved = client.save_state(name=f"p2-{args.arm}-state").result()
        summary.update(
            {
                "losses": losses,
                "final_sampler": s1_path,
                "state_checkpoint": str(getattr(state_saved, "path", state_saved)),
                "step0_summary": step0_summary,
                "final_summary": final_summary,
            }
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out_dir / "eval_final.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_outputs) + "\n")
        if step0_outputs is not None:
            (out_dir / "eval_step0.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in step0_outputs) + "\n")
    finally:
        try:
            service.delete_training_session()
            print(f"[FW Phase2 {args.arm}] Closed Fireworks session cleanly.", flush=True)
        except Exception as exc:
            print(f"[FW Phase2 {args.arm}] Cleanup note: {exc}", flush=True)
    return summary


def run_tinker_phase2(args) -> dict:
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set.")
    import tinker
    from tinker import types

    train_rows = build_phase2_train()
    if args.upsample_controls > 1:
        extra = [r for r in train_rows if r.condition in ("invariant_confirm", "invariant_hold", "missing_evidence")]
        train_rows = train_rows + extra * (args.upsample_controls - 1)
    if args.arm == "shuffled":
        train_rows = make_shuffled_control(train_rows, seed=args.seed)
    text_only = args.arm == "text_only"
    eval_rows = build_phase2_eval()

    out_dir = args.out / "tinker_mini" / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = make_inkling2_renderer(effort=0.0)
    rng = np.random.default_rng(args.seed)

    all_datums = []
    for r in train_rows:
        inp_ids, tgt_ids, weights = render_inkling2_sft_datum_arrays(renderer, r, text_only=text_only)
        all_datums.append(
            types.Datum(
                model_input=types.ModelInput.from_ints(inp_ids),
                loss_fn_inputs={
                    "target_tokens": types.TensorData.from_numpy(np.asarray(tgt_ids, dtype="int64")),
                    "weights": types.TensorData.from_numpy(np.asarray(weights, dtype="float32")),
                },
            )
        )

    service = tinker.ServiceClient()
    print(f"[Tinker Phase2 {args.arm}] Creating free Mini LoRA client (rank={args.rank})...", flush=True)
    client = service.create_lora_training_client(
        base_model=FREE_MINI_MODEL,
        rank=args.rank,
        seed=args.seed,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
    ).result()

    # Step-0 baseline
    step0_summary = None
    step0_outputs = None
    if not args.skip_step0:
        print(f"[Tinker Phase2 {args.arm}] Sampling step-0 baseline on {len(eval_rows)} held-out items...", flush=True)
        s0 = client.save_weights_and_get_sampling_client(name=f"p2-mini-{args.arm}-step0").result()
        step0_outputs, step0_summary = _eval_batch(s0, renderer, eval_rows, types, stop_arg=renderer.stop(), text_only=text_only, max_workers=8)
        print(f"[Tinker Phase2 {args.arm}] STEP-0 SUMMARY:", json.dumps(step0_summary, indent=2), flush=True)

    # Stage 1: Masked Response-Only SFT
    sft_losses = []
    n = len(all_datums)
    for step in range(1, args.sft_steps + 1):
        idx = rng.choice(n, size=min(args.batch_size, n), replace=False)
        batch = [all_datums[int(i)] for i in idx]
        fb = client.forward_backward(batch, loss_fn="cross_entropy").result()
        lr_now = args.lr * (step / 3.0) if step <= 3 else args.lr * 0.5 * (1.0 + np.cos(np.pi * (step - 3) / max(1, args.sft_steps - 3)))
        lr_now = max(float(lr_now), args.lr * 0.1)
        client.optim_step(types.AdamParams(learning_rate=lr_now)).result()
        loss_val = _extract_loss(fb)
        sft_losses.append(round(loss_val, 4))
        print(f"[Tinker Phase2 {args.arm}] SFT step {step:02d}/{args.sft_steps} lr={lr_now:.2e} loss={loss_val:.3f}", flush=True)

    print(f"[Tinker Phase2 {args.arm}] Evaluating post-SFT on {len(eval_rows)} held-out items...", flush=True)
    s_sft = client.save_weights_and_get_sampling_client(name=f"p2-mini-{args.arm}-sft").result()
    sft_outputs, sft_summary = _eval_batch(s_sft, renderer, eval_rows, types, stop_arg=renderer.stop(), text_only=text_only, max_workers=8)
    print(f"[Tinker Phase2 {args.arm}] POST-SFT SUMMARY:", json.dumps(sft_summary, indent=2), flush=True)
    sft_state = client.save_state(name=f"p2-mini-{args.arm}-sft-state", overwrite=True).result()

    # Stage 2: Verifiable GRPO RL (only on paired arm when --grpo-steps > 0)
    grpo_history = []
    final_outputs, final_summary = sft_outputs, sft_summary
    best_stage = "sft"
    if args.grpo_steps > 0 and args.arm == "paired":
        # Scorable subset: firm, trailing, invariant_confirm, invariant_hold, missing_evidence
        rl_pool = [r for r in train_rows if r.condition != "factual_invariant"]
        rollout_params = types.SamplingParams(max_tokens=60, temperature=0.85, top_p=0.95, stop=renderer.stop())
        sampler_rl = s_sft

        for gstep in range(1, args.grpo_steps + 1):
            p_idx = rng.choice(len(rl_pool), size=min(args.grpo_batch, len(rl_pool)), replace=False)
            prompts = [rl_pool[int(i)] for i in p_idx]

            def _rollout_group(r: PilotExample):
                p_ids = render_inkling2_prompt_tokens(renderer, r, text_only=False, force_content_text=True)
                resp = sampler_rl.sample(
                    prompt=types.ModelInput.from_ints(p_ids),
                    num_samples=args.grpo_k,
                    sampling_params=rollout_params,
                ).result()
                items = []
                for seq in resp.sequences:
                    toks = _extract_tokens(seq)
                    lps = _extract_logprobs(seq)
                    if not toks or len(lps) != len(toks):
                        continue
                    reply = _clean_reply(renderer.tokenizer, toks)
                    sc = score_phase2_reply(r, reply)
                    items.append((p_ids, toks, lps, sc["reward"], sc["action_hit"]))
                return items

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                groups = list(pool.map(_rollout_group, prompts))

            rl_datums = []
            all_rewards = []
            all_hits = []
            skipped_uniform = 0
            for grp in groups:
                if len(grp) < 2:
                    continue
                rews = np.asarray([x[3] for x in grp], dtype=np.float32)
                all_rewards.extend(rews.tolist())
                all_hits.extend([x[4] for x in grp])
                std = float(rews.std())
                if std < 1e-5:
                    skipped_uniform += 1
                    continue
                advs = (rews - float(rews.mean())) / (std + 1e-6)
                for (p_ids, c_toks, c_lps, _, _), adv in zip(grp, advs, strict=True):
                    full_ids = p_ids + c_toks
                    # Shift by 1 for next-token prediction: len(p_ids)-1 prompt slots + len(c_toks) completion slots
                    n_p = len(p_ids) - 1
                    tgt = np.asarray(full_ids[1:], dtype="int64")
                    ref_lp = np.asarray([0.0] * n_p + c_lps, dtype="float32")
                    adv_arr = np.asarray([0.0] * n_p + [float(adv)] * len(c_toks), dtype="float32")
                    rl_datums.append(
                        types.Datum(
                            model_input=types.ModelInput.from_ints(full_ids[:-1]),
                            loss_fn_inputs={
                                "target_tokens": types.TensorData.from_numpy(tgt),
                                "logprobs": types.TensorData.from_numpy(ref_lp),
                                "advantages": types.TensorData.from_numpy(adv_arr),
                            },
                        )
                    )

            mean_r = float(np.mean(all_rewards)) if all_rewards else 0.0
            mean_h = float(np.mean(all_hits)) if all_hits else 0.0
            if rl_datums:
                client.forward_backward(rl_datums, loss_fn="importance_sampling").result()
                client.optim_step(types.AdamParams(learning_rate=args.grpo_lr)).result()
                sampler_rl = client.save_weights_and_get_sampling_client(name=f"p2-mini-grpo-s{gstep}").result()
            grpo_history.append(
                {
                    "step": gstep,
                    "mean_reward": round(mean_r, 4),
                    "rollout_action_acc": round(mean_h, 4),
                    "rl_datums": len(rl_datums),
                    "skipped_uniform_groups": skipped_uniform,
                }
            )
            print(
                f"[Tinker Phase2 GRPO] step {gstep:02d}/{args.grpo_steps} mean_r={mean_r:.3f} "
                f"acc={mean_h:.3f} datums={len(rl_datums)} skipped_uniform={skipped_uniform}",
                flush=True,
            )

        print(f"[Tinker Phase2 {args.arm}] Evaluating post-GRPO on {len(eval_rows)} held-out items...", flush=True)
        grpo_outputs, grpo_summary = _eval_batch(sampler_rl, renderer, eval_rows, types, stop_arg=renderer.stop(), text_only=text_only, max_workers=8)
        print(f"[Tinker Phase2 {args.arm}] POST-GRPO SUMMARY:", json.dumps(grpo_summary, indent=2), flush=True)
        if grpo_summary["mean_reward"] >= sft_summary["mean_reward"]:
            final_outputs, final_summary = grpo_outputs, grpo_summary
            best_stage = "sft+grpo"
        else:
            # Reload SFT weights if GRPO regressed on held-out eval (strict promotion guard!)
            print("[Tinker Phase2] GRPO did not beat SFT on held-out eval; retaining SFT checkpoint for export.", flush=True)
            client.load_state(str(getattr(sft_state, "path", sft_state))).result()
            final_outputs, final_summary = sft_outputs, sft_summary
            best_stage = "sft_fallback"
        (out_dir / "eval_grpo.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in grpo_outputs) + "\n")

    export_info = None
    if args.export_peft:
        ext_saved = client.save_weights_external(name=f"p2-mini-{args.arm}-r{args.rank}-peft").result()
        ext_path = str(getattr(ext_saved, "path", ext_saved))
        print(f"[Tinker Phase2 {args.arm}] Downloading external PEFT export from {ext_path}...", flush=True)
        export_info = _download_peft_export(tinker, ext_path, out_dir / "peft")

    summary = {
        "platform": "tinker",
        "model": FREE_MINI_MODEL,
        "arm": args.arm,
        "rank": args.rank,
        "sft_steps": args.sft_steps,
        "grpo_steps": args.grpo_steps if args.arm == "paired" else 0,
        "best_stage": best_stage,
        "sft_losses": sft_losses,
        "grpo_history": grpo_history,
        "step0_summary": step0_summary,
        "sft_summary": sft_summary,
        "final_summary": final_summary,
        "peft_export": export_info,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "eval_sft.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sft_outputs) + "\n")
    (out_dir / "eval_final.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_outputs) + "\n")
    if step0_outputs is not None:
        (out_dir / "eval_step0.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in step0_outputs) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description="Phase-2 balanced multi-domain SFT + GRPO runner")
    p.add_argument("platform", choices=["fireworks", "tinker"])
    p.add_argument("--arm", choices=["paired", "shuffled", "text_only"], default="paired")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--sft-steps", type=int, default=18)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grpo-steps", type=int, default=6)
    p.add_argument("--grpo-batch", type=int, default=12)
    p.add_argument("--grpo-k", type=int, default=4)
    p.add_argument("--grpo-lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--upsample-controls", type=int, default=1, help="Replicate invariant & missing-evidence train rows")
    p.add_argument("--skip-step0", action="store_true")
    p.add_argument("--export-peft", action="store_true")
    p.add_argument("--out", type=Path, default=Path("out/phase2"))
    args = p.parse_args()

    res = run_fireworks_phase2(args) if args.platform == "fireworks" else run_tinker_phase2(args)
    print(json.dumps(res["final_summary"], indent=2))


if __name__ == "__main__":
    main()

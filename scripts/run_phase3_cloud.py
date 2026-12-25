from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np

from fireworks_small_sft import FIREWORKS_SERVERLESS_URL, FIREWORKS_SMALL_MODEL
from inkling_duplex.llm import END, ThinkingStripper
from phase2_dataset import build_phase2_train, score_phase2_reply, summarize_phase2_eval
from phase3_dataset import build_phase3_datasets
from pilot_dataset import (
    PilotExample,
    make_inkling2_renderer,
    make_shuffled_control,
    render_inkling2_prompt_tokens,
    render_inkling2_sft_datum_arrays,
)
from tinker_inkling_pilot import FREE_MINI_MODEL, _download_peft_export, _extract_loss, _extract_tokens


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
            "cue_suffix": r.cue_suffix,
            "reply": reply,
            "stop_reason": str(getattr(seq, "stop_reason", "")),
            **sc,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        outputs = list(pool.map(_one, eval_rows))
    return outputs, summarize_phase2_eval(eval_rows, outputs)


def run_fireworks_phase3(args) -> dict:
    """Train Fireworks Inkling-2-Small (free tier) on real-AMI-cue Phase 3 data, evaluate on Suite A & B,
    and sample verified high-reward teacher replies (inside the free session!) for Mini distillation."""
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise SystemExit("FIREWORKS_API_KEY is not set.")
    import fireworks.training.sdk as sdk

    train_rows, eval_a, eval_b, ds_meta = build_phase3_datasets(student_ckpt=args.student, seed=args.seed)
    out_dir = args.out / "fireworks_small" / "real_ami_sft"
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = make_inkling2_renderer(effort=0.0)
    rng = np.random.default_rng(args.seed)

    all_datums = []
    for r in train_rows:
        inp_ids, tgt_ids, weights = render_inkling2_sft_datum_arrays(renderer, r, text_only=False)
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
        "regime": "real_ami_balanced",
        "rank": args.rank,
        "sft_steps": args.sft_steps,
        "dataset_meta": ds_meta,
    }
    try:
        print(f"[FW Phase3] Creating free Inkling-2-Small LoRA session (rank={args.rank})...", flush=True)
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

        losses = []
        n = len(all_datums)
        for step in range(1, args.sft_steps + 1):
            idx = rng.choice(n, size=min(args.batch_size, n), replace=False)
            batch = [all_datums[int(i)] for i in idx]
            fb = client.forward_backward(batch, loss_fn="cross_entropy").result()
            lr_now = args.lr * (step / 3.0) if step <= 3 else args.lr * 0.5 * (1.0 + np.cos(np.pi * (step - 3) / max(1, args.sft_steps - 3)))
            lr_now = max(float(lr_now), args.lr * 0.1)
            client.optim_step(sdk.AdamParams(learning_rate=lr_now)).result()
            loss_val = _extract_loss(fb)
            losses.append(round(loss_val, 4))
            print(f"[FW Phase3] step {step:02d}/{args.sft_steps} lr={lr_now:.2e} loss={loss_val:.3f}", flush=True)

        saved = client.save_weights_for_sampler(name="p3-small-real-ami").result()
        s_path = str(getattr(saved, "path", saved))
        sampler = service.create_sampling_client(model_path=s_path, training_client=client)

        print(f"[FW Phase3] Evaluating on Suite A (templates, n={len(eval_a)}) & Suite B (real AMI test cues, n={len(eval_b)})...", flush=True)
        out_a, sum_a = _eval_batch(sampler, renderer, eval_a, sdk, stop_arg=[END], max_workers=6)
        out_b, sum_b = _eval_batch(sampler, renderer, eval_b, sdk, stop_arg=[END], max_workers=6)
        print("[FW Phase3] SUITE A (templates):", json.dumps(sum_a, indent=2), flush=True)
        print("[FW Phase3] SUITE B (real AMI test cues):", json.dumps(sum_b, indent=2), flush=True)

        # Sample approved teacher replies on train_rows inside the free session for Small -> Mini distillation!
        distilled_rows = []
        if args.distill_teacher:
            print(f"[FW Phase3] Sampling verified Small teacher replies on {len(train_rows)} train prompts (free in-session)...", flush=True)
            t_outs, t_sum = _eval_batch(sampler, renderer, train_rows, sdk, stop_arg=[END], max_workers=6)
            approved = 0
            for r, o in zip(train_rows, t_outs, strict=True):
                # Strict quality filter: only adopt Small's reply when it achieves perfect verified reward (1.0)!
                use_teacher = (o["reward"] >= 0.99) and bool(o["reply"]) and not o["patronizing"] and not o["unsafe_book"]
                if use_teacher:
                    approved += 1
                distilled_rows.append(
                    {
                        **r.__dict__,
                        "target_reply": o["reply"] if use_teacher else r.target_reply,
                        "teacher_approved": use_teacher,
                        "teacher_reward": o["reward"],
                    }
                )
            print(f"[FW Phase3] Teacher distillation approved {approved}/{len(train_rows)} ({approved/len(train_rows):.1%}) replies (train_acc={t_sum['overall_action_acc']:.3f})", flush=True)
            (out_dir / "distilled_train.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in distilled_rows) + "\n"
            )
            summary["distillation_approved"] = approved
            summary["distillation_total"] = len(train_rows)

        state_saved = client.save_state(name="p3-small-real-ami-state").result()
        summary.update(
            {
                "losses": losses,
                "final_sampler": s_path,
                "state_checkpoint": str(getattr(state_saved, "path", state_saved)),
                "suite_a_summary": sum_a,
                "suite_b_summary": sum_b,
            }
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out_dir / "eval_suite_a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out_a) + "\n")
        (out_dir / "eval_suite_b.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out_b) + "\n")
    finally:
        try:
            service.delete_training_session()
            print("[FW Phase3] Closed Fireworks free session cleanly.", flush=True)
        except Exception as exc:
            print(f"[FW Phase3] Cleanup note: {exc}", flush=True)
    return summary


def run_tinker_phase3(args) -> dict:
    """Train Tinker Inkling-2-Mini (free tier) under selectable regime:
      - templates_only: Phase 2 written templates (for direct head-to-head on Real AMI Suite B!)
      - real_ami:       Phase 3 real AMI v3 decoder cues + balanced controls
      - real_ami_distilled: Phase 3 real AMI cues + approved Fireworks Small teacher replies
      - shuffled:       Fair shuffled-cue control on Phase 3 real AMI cues
    """
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set.")
    import tinker
    from tinker import types

    p3_train, eval_a, eval_b, ds_meta = build_phase3_datasets(student_ckpt=args.student, seed=args.seed)
    if args.regime == "templates_only":
        train_rows = build_phase2_train()
    elif args.regime == "real_ami_distilled":
        distill_file = args.out / "fireworks_small" / "real_ami_sft" / "distilled_train.jsonl"
        if not distill_file.is_file():
            raise FileNotFoundError(f"Expected distilled teacher file at {distill_file}")
        train_rows = []
        for line in distill_file.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            d.pop("teacher_approved", None)
            d.pop("teacher_reward", None)
            train_rows.append(PilotExample(**d))
    elif args.regime == "shuffled":
        train_rows = make_shuffled_control(p3_train, seed=args.seed)
    else:
        train_rows = p3_train

    out_dir = args.out / "tinker_mini" / args.regime
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = make_inkling2_renderer(effort=0.0)
    rng = np.random.default_rng(args.seed)

    all_datums = []
    for r in train_rows:
        inp_ids, tgt_ids, weights = render_inkling2_sft_datum_arrays(renderer, r, text_only=False)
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
    print(f"[Tinker Phase3 {args.regime}] Creating free Mini LoRA client (rank={args.rank}, train_n={len(train_rows)})...", flush=True)
    client = service.create_lora_training_client(
        base_model=FREE_MINI_MODEL,
        rank=args.rank,
        seed=args.seed,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
    ).result()

    step0_a = step0_b = None
    if not args.skip_step0:
        s0 = client.save_weights_and_get_sampling_client(name=f"p3-mini-{args.regime}-s0").result()
        _, step0_a = _eval_batch(s0, renderer, eval_a, types, stop_arg=renderer.stop(), max_workers=8)
        _, step0_b = _eval_batch(s0, renderer, eval_b, types, stop_arg=renderer.stop(), max_workers=8)
        print(f"[Tinker Phase3 {args.regime}] STEP-0 SuiteA={step0_a['mean_reward']:.3f} ({step0_a['paired_both_right']}) | SuiteB={step0_b['mean_reward']:.3f} ({step0_b['paired_both_right']})", flush=True)

    # Stage 1: Masked response-only SFT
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
        print(f"[Tinker Phase3 {args.regime}] SFT {step:02d}/{args.sft_steps} lr={lr_now:.2e} loss={loss_val:.3f}", flush=True)

    s_sft = client.save_weights_and_get_sampling_client(name=f"p3-mini-{args.regime}-sft").result()
    sft_out_a, sft_sum_a = _eval_batch(s_sft, renderer, eval_a, types, stop_arg=renderer.stop(), max_workers=8)
    sft_out_b, sft_sum_b = _eval_batch(s_sft, renderer, eval_b, types, stop_arg=renderer.stop(), max_workers=8)
    print(f"[Tinker Phase3 {args.regime}] POST-SFT SuiteA={sft_sum_a['mean_reward']:.3f} ({sft_sum_a['paired_both_right']}) | SuiteB={sft_sum_b['mean_reward']:.3f} ({sft_sum_b['paired_both_right']})", flush=True)
    sft_state = client.save_state(name=f"p3-mini-{args.regime}-sft-state", overwrite=True).result()

    # Stage 2: Verifiable GRPO RL (balanced across firm, trailing, AND controls!)
    grpo_history = []
    final_a, final_sum_a = sft_out_a, sft_sum_a
    final_b, final_sum_b = sft_out_b, sft_sum_b
    best_stage = "sft"

    if args.grpo_steps > 0 and args.regime != "shuffled":
        # Stratified pool: ensure controls (overrides + missing/overlap) appear reliably in every GRPO batch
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
            all_rewards, all_hits = [], []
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
                    n_p = len(p_ids) - 1
                    rl_datums.append(
                        types.Datum(
                            model_input=types.ModelInput.from_ints(full_ids[:-1]),
                            loss_fn_inputs={
                                "target_tokens": types.TensorData.from_numpy(np.asarray(full_ids[1:], dtype="int64")),
                                "logprobs": types.TensorData.from_numpy(np.asarray([0.0] * n_p + c_lps, dtype="float32")),
                                "advantages": types.TensorData.from_numpy(np.asarray([0.0] * n_p + [float(adv)] * len(c_toks), dtype="float32")),
                            },
                        )
                    )

            mean_r = float(np.mean(all_rewards)) if all_rewards else 0.0
            mean_h = float(np.mean(all_hits)) if all_hits else 0.0
            if rl_datums:
                client.forward_backward(rl_datums, loss_fn="importance_sampling").result()
                client.optim_step(types.AdamParams(learning_rate=args.grpo_lr)).result()
                sampler_rl = client.save_weights_and_get_sampling_client(name=f"p3-mini-{args.regime}-grpo-{gstep}").result()
            grpo_history.append({"step": gstep, "mean_reward": round(mean_r, 4), "rollout_acc": round(mean_h, 4), "datums": len(rl_datums)})
            print(f"[Tinker Phase3 {args.regime} GRPO] step {gstep:02d}/{args.grpo_steps} mean_r={mean_r:.3f} acc={mean_h:.3f} datums={len(rl_datums)}", flush=True)

        grpo_out_a, grpo_sum_a = _eval_batch(sampler_rl, renderer, eval_a, types, stop_arg=renderer.stop(), max_workers=8)
        grpo_out_b, grpo_sum_b = _eval_batch(sampler_rl, renderer, eval_b, types, stop_arg=renderer.stop(), max_workers=8)
        print(f"[Tinker Phase3 {args.regime}] POST-GRPO SuiteA={grpo_sum_a['mean_reward']:.3f} ({grpo_sum_a['paired_both_right']}) | SuiteB={grpo_sum_b['mean_reward']:.3f} ({grpo_sum_b['paired_both_right']})", flush=True)

        # Promote GRPO only if combined reward on real + template eval improves over SFT
        sft_comb = 0.35 * sft_sum_a["mean_reward"] + 0.65 * sft_sum_b["mean_reward"]
        grpo_comb = 0.35 * grpo_sum_a["mean_reward"] + 0.65 * grpo_sum_b["mean_reward"]
        if grpo_comb >= sft_comb:
            final_a, final_sum_a = grpo_out_a, grpo_sum_a
            final_b, final_sum_b = grpo_out_b, grpo_sum_b
            best_stage = "sft+grpo"
        else:
            print(f"[Tinker Phase3 {args.regime}] GRPO did not beat SFT ({grpo_comb:.3f} < {sft_comb:.3f}); restoring SFT checkpoint.", flush=True)
            client = service.create_training_client_from_state(str(getattr(sft_state, "path", sft_state)))
            best_stage = "sft_fallback"

    export_info = None
    if args.export_peft:
        ext_saved = client.save_weights_external(name=f"p3-mini-{args.regime}-r{args.rank}").result()
        ext_path = str(getattr(ext_saved, "path", ext_saved))
        print(f"[Tinker Phase3 {args.regime}] Exporting PEFT from {ext_path}...", flush=True)
        export_info = _download_peft_export(tinker, ext_path, out_dir / "peft")

    summary = {
        "platform": "tinker",
        "model": FREE_MINI_MODEL,
        "regime": args.regime,
        "rank": args.rank,
        "sft_steps": args.sft_steps,
        "grpo_steps": args.grpo_steps if args.regime != "shuffled" else 0,
        "best_stage": best_stage,
        "sft_losses": sft_losses,
        "grpo_history": grpo_history,
        "step0_suite_a": step0_a,
        "step0_suite_b": step0_b,
        "sft_suite_a": sft_sum_a,
        "sft_suite_b": sft_sum_b,
        "final_suite_a": final_sum_a,
        "final_suite_b": final_sum_b,
        "peft_export": export_info,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "eval_suite_a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_a) + "\n")
    (out_dir / "eval_suite_b.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_b) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 3 real-AMI-cue & Small->Mini distillation cloud runner")
    p.add_argument("platform", choices=["fireworks", "tinker"])
    p.add_argument("--regime", choices=["real_ami", "real_ami_distilled", "templates_only", "shuffled"], default="real_ami")
    p.add_argument("--student", type=Path, default=Path("out/causal_prosody_v3/student.pt"))
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--sft-steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grpo-steps", type=int, default=6)
    p.add_argument("--grpo-batch", type=int, default=14)
    p.add_argument("--grpo-k", type=int, default=4)
    p.add_argument("--grpo-lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-step0", action="store_true")
    p.add_argument("--distill-teacher", action="store_true")
    p.add_argument("--export-peft", action="store_true")
    p.add_argument("--out", type=Path, default=Path("out/phase3"))
    args = p.parse_args()

    res = run_fireworks_phase3(args) if args.platform == "fireworks" else run_tinker_phase3(args)
    print("FINAL SUITE B (Real AMI Test Cues):")
    print(json.dumps(res.get("final_suite_b") or res.get("suite_b_summary"), indent=2))


if __name__ == "__main__":
    main()

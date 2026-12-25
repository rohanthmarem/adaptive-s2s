from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np

from fireworks_small_sft import FIREWORKS_SERVERLESS_URL, FIREWORKS_SMALL_MODEL
from inkling_duplex.llm import END
from phase4_emotion_dataset import build_phase4_datasets, score_phase4_reply, summarize_phase4_eval
from phase5_dataset import build_phase5_datasets
from pilot_dataset import (
    PilotExample,
    make_inkling2_renderer,
    make_shuffled_control,
    render_inkling2_prompt_tokens,
    render_inkling2_sft_datum_arrays,
)
from run_phase3_cloud import _clean_reply, _extract_logprobs
from run_phase3_kl_grpo import _build_sft_datums, compute_kl_anchored_advantages, sample_stratified_batch, stratify_pools
from tinker_inkling_pilot import FREE_MINI_MODEL, _download_peft_export, _extract_loss, _extract_tokens
from verify_inkling_lora_gguf import convert_tinker_peft_to_gguf


def _eval_p4_batch(sampler, renderer, eval_rows: list[PilotExample], types_mod, *, stop_arg, max_workers: int = 8) -> tuple[list[dict], dict]:
    params = types_mod.SamplingParams(max_tokens=72, temperature=0.0, stop=stop_arg)

    def _one(r: PilotExample) -> dict:
        prompt_ids = render_inkling2_prompt_tokens(renderer, r, text_only=False, force_content_text=True)
        fut = sampler.sample(prompt=types_mod.ModelInput.from_ints(prompt_ids), num_samples=1, sampling_params=params)
        resp = fut.result() if hasattr(fut, "result") else fut
        seq = resp.sequences[0]
        reply = _clean_reply(renderer.tokenizer, _extract_tokens(seq))
        sc = score_phase4_reply(r, reply)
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
    return outputs, summarize_phase4_eval(eval_rows, outputs)


def p4_pareto_score(summary: dict) -> float:
    return round(
        0.45 * float(summary["mean_reward"])
        + 0.30 * float(summary["emotion_acc"])
        + 0.25 * float(summary["invariance_ctrl_acc"])
        - 0.50 * float(summary["patronizing_or_leak_rate"]),
        5,
    )


def run_fireworks_p4(args) -> dict:
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise SystemExit("FIREWORKS_API_KEY is not set.")
    import fireworks.training.sdk as sdk

    ds_choice = getattr(args, "dataset", "phase4")
    if ds_choice == "phase5":
        train_rows, eval_rows, ds_meta = build_phase5_datasets(v5_dir=args.v4_dir, seed=args.seed)
    else:
        train_rows, eval_rows, ds_meta = build_phase4_datasets(v4_dir=args.v4_dir, seed=args.seed)
    out_dir = args.out / "fireworks_small" / "multi_emotion_sft"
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
    try:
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
        c_cnt = collections.Counter(r.condition for r in train_rows)
        sft_p = np.asarray([1.0 / max(1, c_cnt[r.condition]) ** 0.50 for r in train_rows], dtype=np.float64)
        sft_p /= sft_p.sum()
        for step in range(1, args.sft_steps + 1):
            idx = rng.choice(n, size=min(args.batch_size, n), replace=False, p=(sft_p if ds_choice == "phase5" else None))
            fb = client.forward_backward([all_datums[int(i)] for i in idx], loss_fn="cross_entropy").result()
            lr_now = args.lr * (step / 3.0) if step <= 3 else args.lr * 0.5 * (1.0 + np.cos(np.pi * (step - 3) / max(1, args.sft_steps - 3)))
            client.optim_step(sdk.AdamParams(learning_rate=max(float(lr_now), args.lr * 0.1))).result()
            losses.append(round(_extract_loss(fb), 4))
            print(f"[FW P4] step {step:02d}/{args.sft_steps} loss={losses[-1]:.3f}", flush=True)

        saved = client.save_weights_for_sampler(name="p4-small-multiemotion").result()
        s_path = str(getattr(saved, "path", saved))
        sampler = service.create_sampling_client(model_path=s_path, training_client=client)

        ev_out, ev_sum = _eval_p4_batch(sampler, renderer, eval_rows, sdk, stop_arg=[END], max_workers=6)
        print("[FW P4] HELD-OUT EVAL:", json.dumps(ev_sum, indent=2), flush=True)

        approved = 0
        if args.distill_teacher:
            t_outs, _ = _eval_p4_batch(sampler, renderer, train_rows, sdk, stop_arg=[END], max_workers=6)
            distilled = []
            for r, o in zip(train_rows, t_outs, strict=True):
                ok = (o["reward"] >= 0.99) and bool(o["reply"]) and not o["patronizing_or_leak"] and not o["unsafe_book"]
                if ok:
                    approved += 1
                distilled.append({**r.__dict__, "target_reply": o["reply"] if ok else r.target_reply, "teacher_approved": ok})
            (out_dir / "distilled_train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in distilled) + "\n")

        summary = {
            "platform": "fireworks",
            "model": FIREWORKS_SMALL_MODEL,
            "losses": losses,
            "eval_summary": ev_sum,
            "distillation_approved": approved,
            "distillation_total": len(train_rows),
            "dataset_meta": ds_meta,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out_dir / "eval.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ev_out) + "\n")
        return summary
    finally:
        try:
            service.delete_training_session()
            print("[FW P4] Closed Fireworks free session cleanly.", flush=True)
        except Exception as exc:
            print(f"[FW P4] Cleanup note: {exc}", flush=True)


def run_tinker_p4(args) -> dict:
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set.")
    import tinker
    from tinker import types

    ds_choice = getattr(args, "dataset", "phase4")
    if ds_choice == "phase5":
        train_rows, eval_rows, ds_meta = build_phase5_datasets(v5_dir=args.v4_dir, seed=args.seed)
    else:
        train_rows, eval_rows, ds_meta = build_phase4_datasets(v4_dir=args.v4_dir, seed=args.seed)
    if args.regime == "distilled":
        dfile = args.out / "fireworks_small" / "multi_emotion_sft" / "distilled_train.jsonl"
        if dfile.is_file():
            loaded = []
            for line in dfile.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    d.pop("teacher_approved", None)
                    loaded.append(PilotExample(**d))
            train_rows = loaded
    elif args.regime == "shuffled":
        train_rows = make_shuffled_control(train_rows, seed=args.seed)

    out_dir = args.out / "tinker_mini" / args.regime
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = make_inkling2_renderer(effort=0.0)
    rng = np.random.default_rng(args.seed)

    service = tinker.ServiceClient()
    print(f"[Tinker P4 {args.regime}] Creating free Mini LoRA client (rank={args.rank}, train_n={len(train_rows)}, eval_n={len(eval_rows)})...", flush=True)
    client = service.create_lora_training_client(
        base_model=FREE_MINI_MODEL,
        rank=args.rank,
        seed=args.seed,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
    ).result()

    step0_sum = None
    if not args.skip_step0:
        s0 = client.save_weights_and_get_sampling_client(name=f"p4-mini-{args.regime}-s0").result()
        step0_out, step0_sum = _eval_p4_batch(s0, renderer, eval_rows, types, stop_arg=renderer.stop(), max_workers=8)
        (out_dir / "eval_step0.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in step0_out) + "\n")
        print(f"[Tinker P4 {args.regime}] STEP-0 overall={step0_sum['overall_acc']:.3f} emo={step0_sum['emotion_acc']:.3f} ctrl={step0_sum['invariance_ctrl_acc']:.3f} 4way={step0_sum['four_way_3plus']}", flush=True)

    # Stage 1: Stratified balanced SFT
    pools = stratify_pools(train_rows)
    all_datums = _build_sft_datums(renderer, train_rows, types)
    sft_losses = []
    n = len(all_datums)
    c_cnt = collections.Counter(r.condition for r in train_rows)
    sft_p = np.asarray([1.0 / max(1, c_cnt[r.condition]) ** 0.50 for r in train_rows], dtype=np.float64)
    sft_p /= sft_p.sum()
    for step in range(1, args.sft_steps + 1):
        idx = rng.choice(n, size=min(args.batch_size, n), replace=False, p=(sft_p if ds_choice == "phase5" else None))
        fb = client.forward_backward([all_datums[int(i)] for i in idx], loss_fn="cross_entropy").result()
        lr_now = args.lr * (step / 3.0) if step <= 3 else args.lr * 0.5 * (1.0 + np.cos(np.pi * (step - 3) / max(1, args.sft_steps - 3)))
        client.optim_step(types.AdamParams(learning_rate=max(float(lr_now), args.lr * 0.1))).result()
        sft_losses.append(round(_extract_loss(fb), 4))
        if step % 4 == 0 or step == args.sft_steps:
            print(f"[Tinker P4 {args.regime}] SFT {step:02d}/{args.sft_steps} loss={sft_losses[-1]:.3f}", flush=True)

    sft_ref = client.save_weights_and_get_sampling_client(name=f"p4-mini-{args.regime}-sft").result()
    sft_out, sft_sum = _eval_p4_batch(sft_ref, renderer, eval_rows, types, stop_arg=renderer.stop(), max_workers=8)
    best_score = p4_pareto_score(sft_sum)
    best_stage = "sft"
    best_out, best_sum = sft_out, sft_sum
    best_ext_path = ""
    best_sampler_path = ""
    tag_p = "p5" if ds_choice == "phase5" else "p4"
    if args.regime != "shuffled":
        best_sampler_path = str(getattr(client.save_weights_for_sampler(name=f"{tag_p}-mini-{args.regime}-best-sampler").result(), "path", ""))
    if args.export_peft:
        best_ext_path = str(getattr(client.save_weights_external(name=f"{tag_p}-mini-{args.regime}-best-r{args.rank}").result(), "path", ""))
    print(
        f"[Tinker P4 {args.regime}] POST-SFT overall={sft_sum['overall_acc']:.3f} emo={sft_sum['emotion_acc']:.3f} "
        f"ctrl={sft_sum['invariance_ctrl_acc']:.3f} 4way_all4={sft_sum['four_way_all4']} 4way_3+={sft_sum['four_way_3plus']} pareto={best_score:.4f}",
        flush=True,
    )

    # Stage 2: KL-Anchored Stratified PPO/GRPO (paired / distilled arms only!)
    grpo_history = []
    if args.grpo_steps > 0 and args.regime != "shuffled":
        rl_quotas = {
            "neutral": 2,
            "happy": 2,
            "sad": 2,
            "angry": 2,
            "fearful": 2,
            "surprised": 1,
            "sarcastic": 2,
            "firm": 2,
            "hesitant": 2,
            "invariant_confirm": 2,
            "invariant_hold": 1,
            "missing_evidence": 2,
            "factual_invariant": 1,
        }
        anchor_quotas = {
            "neutral": 2,
            "happy": 2,
            "sad": 2,
            "angry": 2,
            "fearful": 1,
            "surprised": 1,
            "sarcastic": 1,
            "firm": 1,
            "hesitant": 1,
            "invariant_confirm": 2,
            "invariant_hold": 1,
            "missing_evidence": 2,
        }
        rollout_params = types.SamplingParams(max_tokens=64, temperature=0.92, top_p=0.95, stop=renderer.stop())
        sampler_cur = sft_ref

        def _ref_lps(p_ids: list[int], c_toks: list[int]) -> list[float]:
            all_lps = sft_ref.compute_logprobs(types.ModelInput.from_ints(p_ids + c_toks)).result()
            sl = all_lps[len(p_ids) : len(p_ids) + len(c_toks)]
            return [float(x) if x is not None else 0.0 for x in sl]

        for gstep in range(1, args.grpo_steps + 1):
            prompts = sample_stratified_batch(pools, rl_quotas, rng)

            def _rollout_grp(r: PilotExample):
                p_ids = render_inkling2_prompt_tokens(renderer, r, text_only=False, force_content_text=True)
                resp = sampler_cur.sample(prompt=types.ModelInput.from_ints(p_ids), num_samples=args.grpo_k, sampling_params=rollout_params).result()
                items = []
                for seq in resp.sequences:
                    toks = _extract_tokens(seq)
                    lps = _extract_logprobs(seq)
                    if not toks or len(lps) != len(toks):
                        continue
                    sc = score_phase4_reply(r, _clean_reply(renderer.tokenizer, toks))
                    items.append((p_ids, toks, lps, sc["reward"], sc["action_hit"]))
                return r, items

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                groups = list(pool.map(_rollout_grp, prompts))

            ref_jobs = [(gi, ii, it[0], it[1]) for gi, (_, items) in enumerate(groups) for ii, it in enumerate(items)]
            ref_map: dict[tuple[int, int], list[float]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                futs = {pool.submit(_ref_lps, p_ids, toks): (gi, ii) for gi, ii, p_ids, toks in ref_jobs}
                for fut, key in futs.items():
                    ref_map[key] = fut.result()

            rl_datums = []
            all_r, all_h, kls = [], [], []
            ufail: list[PilotExample] = []
            for gi, (r, items) in enumerate(groups):
                if len(items) < 2:
                    continue
                rews = np.asarray([x[3] for x in items], dtype=np.float32)
                hits = [bool(x[4]) for x in items]
                all_r.extend(rews.tolist())
                all_h.extend(hits)
                tok_advs_grp, grp_kl = compute_kl_anchored_advantages(
                    rews, [x[2] for x in items], [ref_map[(gi, ii)] for ii in range(len(items))], kl_beta=args.kl_beta
                )
                kls.append(grp_kl)
                if float(rews.std()) < 1e-5:
                    if not any(hits):
                        ufail.append(r)
                    if abs(grp_kl) < 0.02:
                        continue
                for (p_ids, c_toks, c_lps, _, _), tok_advs in zip(items, tok_advs_grp, strict=True):
                    full_ids = p_ids + c_toks
                    n_p = len(p_ids) - 1
                    rl_datums.append(
                        types.Datum(
                            model_input=types.ModelInput.from_ints(full_ids[:-1]),
                            loss_fn_inputs={
                                "target_tokens": types.TensorData.from_numpy(np.asarray(full_ids[1:], dtype="int64")),
                                "logprobs": types.TensorData.from_numpy(np.asarray([0.0] * n_p + c_lps, dtype="float32")),
                                "advantages": types.TensorData.from_numpy(np.asarray([0.0] * n_p + tok_advs, dtype="float32")),
                            },
                        )
                    )

            if rl_datums:
                client.forward_backward(rl_datums, loss_fn="ppo").result()
                client.optim_step(types.AdamParams(learning_rate=args.grpo_lr)).result()

            if args.anchor_lr > 0.0:
                anc_rows = sample_stratified_batch(pools, anchor_quotas, rng)
                seen = {r.example_id for r in anc_rows}
                for r in ufail:
                    if r.example_id not in seen:
                        anc_rows.append(r)
                        seen.add(r.example_id)
                frac = (gstep - 1) / max(1, args.grpo_steps - 1)
                lr_anc = float(args.anchor_lr * (1.0 - 0.70 * frac))
                client.forward_backward(_build_sft_datums(renderer, anc_rows, types), loss_fn="cross_entropy").result()
                client.optim_step(types.AdamParams(learning_rate=lr_anc)).result()

            sampler_cur = client.save_weights_and_get_sampling_client(name=f"p4-mini-{args.regime}-kl-{gstep}").result()
            mean_kl = float(np.mean(kls)) if kls else 0.0
            rec = {
                "step": gstep,
                "mean_reward": round(float(np.mean(all_r)) if all_r else 0.0, 4),
                "rollout_acc": round(float(np.mean(all_h)) if all_h else 0.0, 4),
                "mean_kl_nats": round(mean_kl, 4),
                "rl_datums": len(rl_datums),
                "uniform_fail": len(ufail),
            }
            print(f"[Tinker P4 {args.regime} KL-GRPO] step {gstep:02d}/{args.grpo_steps} r={rec['mean_reward']:.3f} acc={rec['rollout_acc']:.3f} kl={mean_kl:+.3f} ufail={len(ufail)}", flush=True)

            if gstep % 2 == 0 or gstep == args.grpo_steps:
                ev_out, ev_sum = _eval_p4_batch(sampler_cur, renderer, eval_rows, types, stop_arg=renderer.stop(), max_workers=8)
                ps = p4_pareto_score(ev_sum)
                rec["eval_summary"] = ev_sum
                rec["pareto_score"] = ps
                print(
                    f"[Tinker P4 {args.regime} EVAL s{gstep:02d}] overall={ev_sum['overall_acc']:.3f} emo={ev_sum['emotion_acc']:.3f} "
                    f"ctrl={ev_sum['invariance_ctrl_acc']:.3f} 4way_all4={ev_sum['four_way_all4']} 4way_3+={ev_sum['four_way_3plus']} pareto={ps:.4f} (best={best_score:.4f})",
                    flush=True,
                )
                if ps > best_score:
                    best_score = ps
                    best_stage = f"sft+kl_grpo_s{gstep}"
                    best_out, best_sum = ev_out, ev_sum
                    best_sampler_path = str(getattr(client.save_weights_for_sampler(name=f"{tag_p}-mini-{args.regime}-best-s{gstep}-sampler").result(), "path", ""))
                    if args.export_peft:
                        best_ext_path = str(getattr(client.save_weights_external(name=f"{tag_p}-mini-{args.regime}-best-s{gstep}-r{args.rank}").result(), "path", ""))
            grpo_history.append(rec)

    export_info = gguf_info = None
    if args.export_peft and best_ext_path:
        export_info = _download_peft_export(tinker, best_ext_path, out_dir / "peft")
        gguf_path = out_dir / f"inkling2-mini-{ds_choice}-{args.regime}-lora-f16.gguf"
        gguf_info = convert_tinker_peft_to_gguf(out_dir / "peft", gguf_path)
        print(f"[Tinker {tag_p.upper()} {args.regime}] Verified GGUF LoRA: {gguf_path} ({gguf_info['tensor_count']} tensors, {gguf_info['file_size_mb']} MB)", flush=True)

    summary = {
        "platform": "tinker",
        "model": FREE_MINI_MODEL,
        "dataset": ds_choice,
        "regime": args.regime,
        "rank": args.rank,
        "best_stage": best_stage,
        "best_pareto_score": best_score,
        "best_sampler_path": best_sampler_path,
        "best_external_path": best_ext_path,
        "sft_losses": sft_losses,
        "grpo_history": grpo_history,
        "step0_summary": step0_sum,
        "sft_summary": sft_sum,
        "final_summary": best_sum,
        "peft_export": export_info,
        "gguf_conversion": gguf_info,
        "dataset_meta": ds_meta,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "eval_final.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in best_out) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 4 Multi-Emotion OOF-Grounded Policy Trainer (Fireworks Small + Tinker Mini KL-GRPO)")
    p.add_argument("platform", choices=["fireworks", "tinker"])
    p.add_argument("--regime", choices=["paired", "distilled", "shuffled"], default="paired")
    p.add_argument("--dataset", choices=["phase4", "phase5"], default="phase4")
    p.add_argument("--v4-dir", type=Path, default=Path("out/causal_prosody_v4"))
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--sft-steps", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grpo-steps", type=int, default=6)
    p.add_argument("--grpo-k", type=int, default=6)
    p.add_argument("--kl-beta", type=float, default=0.08)
    p.add_argument("--grpo-lr", type=float, default=3e-5)
    p.add_argument("--anchor-lr", type=float, default=6e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-step0", action="store_true")
    p.add_argument("--distill-teacher", action="store_true")
    p.add_argument("--export-peft", action="store_true")
    p.add_argument("--out", type=Path, default=Path("out/phase4_multiemotion"))
    args = p.parse_args()

    res = run_fireworks_p4(args) if args.platform == "fireworks" else run_tinker_p4(args)
    print(json.dumps(res.get("final_summary") or res.get("eval_summary"), indent=2))


if __name__ == "__main__":
    main()

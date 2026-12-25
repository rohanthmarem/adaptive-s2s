from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np

from phase2_dataset import score_phase2_reply, summarize_phase2_eval
from phase3_dataset import build_phase3_datasets
from pilot_dataset import (
    PilotExample,
    make_inkling2_renderer,
    render_inkling2_prompt_tokens,
    render_inkling2_sft_datum_arrays,
)
from run_phase3_cloud import _clean_reply, _eval_batch, _extract_logprobs
from tinker_inkling_pilot import _download_peft_export, _extract_loss, _extract_tokens
from verify_inkling_lora_gguf import convert_tinker_peft_to_gguf

DEFAULT_SFT_STATE = "tinker://348ff76b-4423-5707-895d-ae83c59a09c4:train:0/weights/p3-mini-real_ami_distilled-sft-state"
DEFAULT_DISTILLED_TRAIN = Path("out/phase3/fireworks_small/real_ami_sft/distilled_train.jsonl")


def load_distilled_train_rows(path: Path = DEFAULT_DISTILLED_TRAIN) -> list[PilotExample]:
    rows: list[PilotExample] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        d.pop("teacher_approved", None)
        d.pop("teacher_reward", None)
        rows.append(PilotExample(**d))
    return rows


def stratify_pools(rows: list[PilotExample]) -> dict[str, list[PilotExample]]:
    pools: dict[str, list[PilotExample]] = collections.defaultdict(list)
    for r in rows:
        pools[r.condition].append(r)
    return dict(pools)


def sample_stratified_batch(
    pools: dict[str, list[PilotExample]],
    quotas: dict[str, int],
    rng: np.random.Generator,
) -> list[PilotExample]:
    batch: list[PilotExample] = []
    for cond, k in quotas.items():
        items = pools.get(cond) or []
        if not items or k <= 0:
            continue
        replace = len(items) < k
        idx = rng.choice(len(items), size=k, replace=replace)
        batch.extend(items[int(i)] for i in idx)
    rng.shuffle(batch)
    return batch


def pareto_selection_score(sum_a: dict, sum_b: dict) -> float:
    """Selection score balancing real unseen-team AMI performance, paired separation, and control safety."""
    bc_b = sum_b.get("by_condition_acc", {})
    bc_a = sum_a.get("by_condition_acc", {})
    pair_b = float(sum_b.get("paired_both_right_rate", 0.0))
    pair_a = float(sum_a.get("paired_both_right_rate", 0.0))
    ctrl_b = (
        0.40 * float(bc_b.get("invariant_confirm", 0.0))
        + 0.40 * float(bc_b.get("missing_evidence", 0.0))
        + 0.20 * float(bc_b.get("invariant_hold", 0.0))
    )
    ctrl_a = (
        0.40 * float(bc_a.get("invariant_confirm", 0.0))
        + 0.40 * float(bc_a.get("missing_evidence", 0.0))
        + 0.20 * float(bc_a.get("invariant_hold", 0.0))
    )
    # Require balanced performance: reward + paired contrast + explicit-override/overlap gating
    score_b = 0.40 * float(sum_b["mean_reward"]) + 0.30 * pair_b + 0.30 * ctrl_b
    score_a = 0.40 * float(sum_a["mean_reward"]) + 0.30 * pair_a + 0.30 * ctrl_a
    # Penalize collapse on either firm or trailing
    collapse_pen = 0.0
    if float(bc_b.get("trailing", 0.0)) < 0.50:
        collapse_pen += 0.25 * (0.50 - float(bc_b.get("trailing", 0.0)))
    if float(bc_b.get("firm", 0.0)) < 0.70:
        collapse_pen += 0.25 * (0.70 - float(bc_b.get("firm", 0.0)))
    return round(0.65 * score_b + 0.35 * score_a - collapse_pen, 5)


def compute_kl_anchored_advantages(
    rewards: np.ndarray,
    policy_lps: list[list[float]],
    ref_lps: list[list[float]],
    kl_beta: float,
    kl_clip: float = 4.0,
) -> tuple[list[list[float]], float]:
    """Compute per-token KL-regularized GRPO advantages relative to static SFT reference logprobs."""
    std = float(rewards.std())
    mean = float(rewards.mean())
    advs_seq = (rewards - mean) / (std + 1e-6) if std >= 1e-5 else np.zeros_like(rewards)
    out: list[list[float]] = []
    kl_vals: list[float] = []
    for a_i, p_lp, r_lp in zip(advs_seq, policy_lps, ref_lps, strict=True):
        token_advs: list[float] = []
        for lp_cur, lp_ref in zip(p_lp, r_lp, strict=True):
            kl_t = float(np.clip(lp_cur - lp_ref, -kl_clip, kl_clip))
            kl_vals.append(kl_t)
            token_advs.append(float(a_i) - kl_beta * kl_t)
        out.append(token_advs)
    mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
    return out, mean_kl


def _build_sft_datums(renderer, rows: list[PilotExample], types_mod) -> list:
    datums = []
    for r in rows:
        inp_ids, tgt_ids, weights = render_inkling2_sft_datum_arrays(renderer, r, text_only=False)
        datums.append(
            types_mod.Datum(
                model_input=types_mod.ModelInput.from_ints(inp_ids),
                loss_fn_inputs={
                    "target_tokens": types_mod.TensorData.from_numpy(np.asarray(tgt_ids, dtype="int64")),
                    "weights": types_mod.TensorData.from_numpy(np.asarray(weights, dtype="float32")),
                },
            )
        )
    return datums


def dry_run_check(args) -> dict:
    train_rows = load_distilled_train_rows(args.distilled_train)
    _, eval_a, eval_b, meta = build_phase3_datasets(student_ckpt=args.student, seed=args.seed)
    pools = stratify_pools(train_rows)
    rng = np.random.default_rng(args.seed)
    quotas = {"firm": 4, "trailing": 4, "invariant_confirm": 4, "invariant_hold": 2, "missing_evidence": 4}
    batch = sample_stratified_batch(pools, quotas, rng)
    counts = dict(collections.Counter(r.condition for r in batch))
    # Verify KL advantage math
    advs, mkl = compute_kl_anchored_advantages(
        np.asarray([1.0, -0.6, 1.0, -0.6], dtype=np.float32),
        [[-0.2, -0.3], [-0.4, -0.1], [-0.1, -0.2], [-0.5, -0.5]],
        [[-0.2, -0.3], [-0.4, -0.1], [-0.5, -0.6], [-0.5, -0.5]],
        kl_beta=0.08,
    )
    assert len(advs) == 4 and mkl > 0.0
    assert advs[2][0] < advs[0][0], "Higher KL divergence from SFT ref must lower token advantage"
    return {
        "mode": "dry_run",
        "state_path": args.state_path,
        "train_rows": len(train_rows),
        "pool_sizes": {k: len(v) for k, v in sorted(pools.items())},
        "sample_batch_counts": counts,
        "eval_a": len(eval_a),
        "eval_b": len(eval_b),
        "kl_sanity_mean_kl": round(mkl, 4),
    }


def run_kl_grpo(args) -> dict:
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set.")
    import tinker
    from tinker import types

    train_rows = load_distilled_train_rows(args.distilled_train)
    _, eval_a, eval_b, ds_meta = build_phase3_datasets(student_ckpt=args.student, seed=args.seed)
    pools = stratify_pools(train_rows)
    renderer = make_inkling2_renderer(effort=0.0)
    rng = np.random.default_rng(args.seed)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    service = tinker.ServiceClient()
    print(f"[KL-GRPO] Restoring distilled SFT state: {args.state_path}", flush=True)
    client_res = service.create_training_client_from_state(args.state_path)
    client = client_res.result() if hasattr(client_res, "result") else client_res

    sft_ref = client.save_weights_and_get_sampling_client(name="p3-kl-grpo-ref-sft").result()
    print("[KL-GRPO] Evaluating restored SFT baseline on Suite A (60) & Real-AMI Suite B (60)...", flush=True)
    base_out_a, base_sum_a = _eval_batch(sft_ref, renderer, eval_a, types, stop_arg=renderer.stop(), max_workers=8)
    base_out_b, base_sum_b = _eval_batch(sft_ref, renderer, eval_b, types, stop_arg=renderer.stop(), max_workers=8)
    base_pareto = pareto_selection_score(base_sum_a, base_sum_b)
    print(
        f"[KL-GRPO] BASELINE SuiteA={base_sum_a['mean_reward']:.3f} ({base_sum_a['paired_both_right']}) "
        f"| SuiteB={base_sum_b['mean_reward']:.3f} ({base_sum_b['paired_both_right']}) "
        f"inv_c={base_sum_b['by_condition_acc'].get('invariant_confirm', 0):.2f} "
        f"miss={base_sum_b['by_condition_acc'].get('missing_evidence', 0):.2f} "
        f"pareto={base_pareto:.4f}",
        flush=True,
    )

    best_score = base_pareto
    best_step = 0
    best_out_a, best_sum_a = base_out_a, base_sum_a
    best_out_b, best_sum_b = base_out_b, base_sum_b
    best_state_path = args.state_path

    rl_quotas = {
        "firm": 4,
        "trailing": 4,
        "invariant_confirm": 4,
        "invariant_hold": 2,
        "missing_evidence": 4,
    }
    anchor_quotas = {
        "firm": 3,
        "trailing": 3,
        "invariant_confirm": 4,
        "invariant_hold": 2,
        "missing_evidence": 4,
    }

    rollout_params = types.SamplingParams(max_tokens=60, temperature=args.temperature, top_p=0.95, stop=renderer.stop())
    sampler_cur = sft_ref
    history: list[dict] = []
    ref_lp_alignment_checked = False

    def _compute_ref_lps(p_ids: list[int], c_toks: list[int]) -> list[float]:
        full = p_ids + c_toks
        fut = sft_ref.compute_logprobs(types.ModelInput.from_ints(full))
        all_lps = fut.result() if hasattr(fut, "result") else fut
        # Index i gives log P(full[i] | full[:i]); completion starts at len(p_ids)
        slice_lps = all_lps[len(p_ids) : len(p_ids) + len(c_toks)]
        return [float(x) if x is not None else 0.0 for x in slice_lps]

    for step in range(1, args.steps + 1):
        prompts = sample_stratified_batch(pools, rl_quotas, rng)

        def _rollout_group(r: PilotExample):
            p_ids = render_inkling2_prompt_tokens(renderer, r, text_only=False, force_content_text=True)
            resp = sampler_cur.sample(
                prompt=types.ModelInput.from_ints(p_ids),
                num_samples=args.k,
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
            return r, items

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            groups = list(pool.map(_rollout_group, prompts))

        # Compute exact static SFT reference logprobs in parallel for every rollout in non-trivial groups
        ref_jobs = []
        for g_idx, (r, items) in enumerate(groups):
            for i_idx, (p_ids, toks, lps, rew, hit) in enumerate(items):
                ref_jobs.append((g_idx, i_idx, p_ids, toks))

        ref_lp_map: dict[tuple[int, int], list[float]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(_compute_ref_lps, p_ids, toks): (g_i, i_i) for g_i, i_i, p_ids, toks in ref_jobs}
            for fut, key in futs.items():
                ref_lp_map[key] = fut.result()

        if not ref_lp_alignment_checked and ref_jobs:
            g0, i0, _, _ = ref_jobs[0]
            p_lps0 = groups[g0][1][i0][2]
            r_lps0 = ref_lp_map[(g0, i0)]
            max_diff = max((abs(a - b) for a, b in zip(p_lps0, r_lps0, strict=True)), default=0.0)
            print(f"[KL-GRPO] Reference compute_logprobs alignment check (step=1, pi=pi_ref): max|diff|={max_diff:.5f}", flush=True)
            ref_lp_alignment_checked = True

        rl_datums = []
        all_rewards: list[float] = []
        all_hits: list[bool] = []
        step_kls: list[float] = []
        uniform_fail_prompts: list[PilotExample] = []
        uniform_pass = 0
        cond_hits: dict[str, list[bool]] = collections.defaultdict(list)

        for g_idx, (r, items) in enumerate(groups):
            if len(items) < 2:
                continue
            rews = np.asarray([x[3] for x in items], dtype=np.float32)
            hits = [bool(x[4]) for x in items]
            all_rewards.extend(rews.tolist())
            all_hits.extend(hits)
            cond_hits[r.condition].extend(hits)

            p_lps_grp = [x[2] for x in items]
            r_lps_grp = [ref_lp_map[(g_idx, i_i)] for i_i in range(len(items))]
            tok_advs_grp, grp_kl = compute_kl_anchored_advantages(rews, p_lps_grp, r_lps_grp, kl_beta=args.kl_beta)
            step_kls.append(grp_kl)

            if float(rews.std()) < 1e-5:
                if not any(hits):
                    uniform_fail_prompts.append(r)
                else:
                    uniform_pass += 1
                # Still apply pure KL pull-back if policy drifted from SFT ref on uniform groups!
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

        # 1) Clipped PPO/GRPO policy update with KL-anchored token advantages
        if rl_datums:
            client.forward_backward(rl_datums, loss_fn=args.loss_fn).result()
            client.optim_step(types.AdamParams(learning_rate=args.grpo_lr)).result()

        # 2) Stratified SFT anchor + zero-variance failure-escape replay (decays smoothly across steps)
        anchor_loss = None
        if args.anchor_lr > 0.0:
            anchor_rows = sample_stratified_batch(pools, anchor_quotas, rng)
            # Include any 0%-hit prompts from this RL step so controls escape zero-variance traps cleanly
            seen_ids = {r.example_id for r in anchor_rows}
            for r in uniform_fail_prompts:
                if r.example_id not in seen_ids:
                    anchor_rows.append(r)
                    seen_ids.add(r.example_id)
            anchor_datums = _build_sft_datums(renderer, anchor_rows, types)
            # Linear decay from anchor_lr to 0.25 * anchor_lr so later steps are dominated by KL-PPO
            frac = (step - 1) / max(1, args.steps - 1)
            lr_anchor_now = float(args.anchor_lr * (1.0 - 0.75 * frac))
            fb_anc = client.forward_backward(anchor_datums, loss_fn="cross_entropy").result()
            client.optim_step(types.AdamParams(learning_rate=lr_anchor_now)).result()
            anchor_loss = round(_extract_loss(fb_anc), 4)

        sampler_cur = client.save_weights_and_get_sampling_client(name=f"p3-kl-grpo-s{step}").result()
        mean_r = float(np.mean(all_rewards)) if all_rewards else 0.0
        mean_h = float(np.mean(all_hits)) if all_hits else 0.0
        mean_kl = float(np.mean(step_kls)) if step_kls else 0.0
        cond_summary = {c: round(float(np.mean(v)), 2) for c, v in sorted(cond_hits.items())}
        step_rec = {
            "step": step,
            "mean_reward": round(mean_r, 4),
            "rollout_acc": round(mean_h, 4),
            "mean_kl_nats": round(mean_kl, 4),
            "rl_datums": len(rl_datums),
            "uniform_fail": len(uniform_fail_prompts),
            "uniform_pass": uniform_pass,
            "anchor_loss": anchor_loss,
            "rollout_acc_by_cond": cond_summary,
        }
        print(
            f"[KL-GRPO] step {step:02d}/{args.steps} r={mean_r:.3f} acc={mean_h:.3f} kl={mean_kl:+.3f} "
            f"datums={len(rl_datums)} ufail={len(uniform_fail_prompts)} anc_loss={anchor_loss} cond={cond_summary}",
            flush=True,
        )

        if step % args.eval_every == 0 or step == args.steps:
            ev_out_a, ev_sum_a = _eval_batch(sampler_cur, renderer, eval_a, types, stop_arg=renderer.stop(), max_workers=8)
            ev_out_b, ev_sum_b = _eval_batch(sampler_cur, renderer, eval_b, types, stop_arg=renderer.stop(), max_workers=8)
            pscore = pareto_selection_score(ev_sum_a, ev_sum_b)
            step_rec["eval_suite_a"] = ev_sum_a
            step_rec["eval_suite_b"] = ev_sum_b
            step_rec["pareto_score"] = pscore
            print(
                f"[KL-GRPO] EVAL step {step:02d} | SuiteA={ev_sum_a['mean_reward']:.3f} ({ev_sum_a['paired_both_right']}) "
                f"| SuiteB={ev_sum_b['mean_reward']:.3f} ({ev_sum_b['paired_both_right']}) "
                f"firm={ev_sum_b['by_condition_acc'].get('firm', 0):.2f} "
                f"trail={ev_sum_b['by_condition_acc'].get('trailing', 0):.2f} "
                f"inv_c={ev_sum_b['by_condition_acc'].get('invariant_confirm', 0):.2f} "
                f"inv_h={ev_sum_b['by_condition_acc'].get('invariant_hold', 0):.2f} "
                f"miss={ev_sum_b['by_condition_acc'].get('missing_evidence', 0):.2f} "
                f"| pareto={pscore:.4f} (best={best_score:.4f})",
                flush=True,
            )
            if pscore > best_score:
                best_score = pscore
                best_step = step
                best_out_a, best_sum_a = ev_out_a, ev_sum_a
                best_out_b, best_sum_b = ev_out_b, ev_sum_b
                saved_st = client.save_state(name="p3-mini-kl-grpo-best-state", overwrite=True).result()
                best_state_path = str(getattr(saved_st, "path", saved_st))
                print(f"[KL-GRPO] *** New best checkpoint at step {step} (pareto={best_score:.4f}) -> {best_state_path}", flush=True)

        history.append(step_rec)

    # Restore best Pareto checkpoint before PEFT export if an earlier step beat the final step
    if best_step != args.steps and best_step > 0:
        print(f"[KL-GRPO] Restoring best Pareto checkpoint from step {best_step}: {best_state_path}", flush=True)
        restored = service.create_training_client_from_state(best_state_path)
        client = restored.result() if hasattr(restored, "result") else restored

    export_info = None
    gguf_info = None
    if args.export_peft:
        ext_saved = client.save_weights_external(name=f"p3-mini-kl-grpo-best-s{best_step}").result()
        ext_path = str(getattr(ext_saved, "path", ext_saved))
        print(f"[KL-GRPO] Exporting winning PEFT weights from {ext_path}...", flush=True)
        export_info = _download_peft_export(tinker, ext_path, out_dir / "peft")
        gguf_path = out_dir / "inkling2-mini-phase3-kl-grpo-lora-f16.gguf"
        gguf_info = convert_tinker_peft_to_gguf(out_dir / "peft", gguf_path)
        print(f"[KL-GRPO] Converted & verified GGUF LoRA: {gguf_path} ({gguf_info['tensor_count']} tensors, {gguf_info['file_size_mb']} MB)", flush=True)

    summary = {
        "platform": "tinker",
        "regime": "real_ami_distilled_kl_grpo",
        "resumed_from": args.state_path,
        "loss_fn": args.loss_fn,
        "kl_beta": args.kl_beta,
        "grpo_lr": args.grpo_lr,
        "anchor_lr": args.anchor_lr,
        "steps": args.steps,
        "k_rollouts": args.k,
        "best_step": best_step,
        "best_pareto_score": best_score,
        "best_state_path": best_state_path,
        "baseline_pareto_score": base_pareto,
        "baseline_suite_a": base_sum_a,
        "baseline_suite_b": base_sum_b,
        "final_suite_a": best_sum_a,
        "final_suite_b": best_sum_b,
        "history": history,
        "peft_export": export_info,
        "gguf_conversion": gguf_info,
        "dataset_meta": ds_meta,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "eval_suite_a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in best_out_a) + "\n")
    (out_dir / "eval_suite_b.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in best_out_b) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="KL-anchored stratified PPO/GRPO resuming from Tinker distilled SFT state")
    p.add_argument("--state-path", default=DEFAULT_SFT_STATE)
    p.add_argument("--distilled-train", type=Path, default=DEFAULT_DISTILLED_TRAIN)
    p.add_argument("--student", type=Path, default=Path("out/causal_prosody_v3/student.pt"))
    p.add_argument("--loss-fn", choices=["ppo", "importance_sampling", "cispo", "gspo"], default="ppo")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--temperature", type=float, default=0.95)
    p.add_argument("--kl-beta", type=float, default=0.08)
    p.add_argument("--grpo-lr", type=float, default=3e-5)
    p.add_argument("--anchor-lr", type=float, default=8e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export-peft", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path, default=Path("out/phase3/tinker_mini/real_ami_distilled_kl_grpo"))
    args = p.parse_args()

    res = dry_run_check(args) if args.dry_run else run_kl_grpo(args)
    print(json.dumps(res.get("final_suite_b") or res, indent=2))


if __name__ == "__main__":
    main()

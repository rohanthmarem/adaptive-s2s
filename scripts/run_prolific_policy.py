from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np

from fireworks_small_sft import FIREWORKS_SERVERLESS_URL, FIREWORKS_SMALL_MODEL
from ingest_prolific_pilot import ingest_pilot_dir, run_smoke_test
from inkling_duplex.llm import END
from phase2_dataset import score_phase2_reply, summarize_phase2_eval
from pilot_dataset import (
    PilotExample,
    make_inkling2_renderer,
    make_shuffled_control,
    render_inkling2_prompt_tokens,
    render_inkling2_sft_datum_arrays,
)
from run_phase3_cloud import _clean_reply, _eval_batch, _extract_logprobs
from run_phase3_kl_grpo import (
    _build_sft_datums,
    compute_kl_anchored_advantages,
    sample_stratified_batch,
    stratify_pools,
)
from tinker_inkling_pilot import FREE_MINI_MODEL, _download_peft_export, _extract_loss, _extract_tokens
from verify_inkling_lora_gguf import convert_tinker_peft_to_gguf


def _load_examples(path: Path) -> list[PilotExample]:
    rows: list[PilotExample] = []
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        d.pop("teacher_approved", None)
        d.pop("teacher_reward", None)
        rows.append(PilotExample(**d))
    return rows


def run_fireworks_prolific_teacher(
    train_rows: list[PilotExample],
    val_rows: list[PilotExample],
    test_rows: list[PilotExample],
    out_dir: Path,
    *,
    rank: int = 8,
    sft_steps: int = 20,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 42,
) -> dict:
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise SystemExit("FIREWORKS_API_KEY is not set.")
    import fireworks.training.sdk as sdk

    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = make_inkling2_renderer(effort=0.0)
    rng = np.random.default_rng(seed)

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
            rank=rank,
            alpha=rank * 2,
            seed=seed,
            train_attn=True,
            train_mlp=False,
            train_unembed=False,
            training_tier="free",
        )
        if hasattr(client, "result"):
            client = client.result()

        losses = []
        n = len(all_datums)
        for step in range(1, sft_steps + 1):
            idx = rng.choice(n, size=min(batch_size, n), replace=False)
            batch = [all_datums[int(i)] for i in idx]
            fb = client.forward_backward(batch, loss_fn="cross_entropy").result()
            lr_now = lr * (step / 3.0) if step <= 3 else lr * 0.5 * (1.0 + np.cos(np.pi * (step - 3) / max(1, sft_steps - 3)))
            lr_now = max(float(lr_now), lr * 0.1)
            client.optim_step(sdk.AdamParams(learning_rate=lr_now)).result()
            losses.append(round(_extract_loss(fb), 4))
            print(f"[FW Prolific] step {step:02d}/{sft_steps} loss={losses[-1]:.3f}", flush=True)

        saved = client.save_weights_for_sampler(name="prolific-small-teacher").result()
        s_path = str(getattr(saved, "path", saved))
        sampler = service.create_sampling_client(model_path=s_path, training_client=client)

        val_out, val_sum = _eval_batch(sampler, renderer, val_rows, sdk, stop_arg=[END], max_workers=6) if val_rows else ([], {})
        test_out, test_sum = _eval_batch(sampler, renderer, test_rows, sdk, stop_arg=[END], max_workers=6) if test_rows else ([], {})

        # Distill verified high-reward Small replies on train_rows inside the free session
        t_outs, _ = _eval_batch(sampler, renderer, train_rows, sdk, stop_arg=[END], max_workers=6)
        distilled = []
        approved = 0
        for r, o in zip(train_rows, t_outs, strict=True):
            ok = (o["reward"] >= 0.99) and bool(o["reply"]) and not o["patronizing"] and not o["unsafe_book"]
            if ok:
                approved += 1
            distilled.append({**r.__dict__, "target_reply": o["reply"] if ok else r.target_reply, "teacher_approved": ok})
        (out_dir / "distilled_train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in distilled) + "\n")
        summary = {
            "platform": "fireworks",
            "model": FIREWORKS_SMALL_MODEL,
            "losses": losses,
            "val_summary": val_sum,
            "test_summary": test_sum,
            "distillation_approved": approved,
            "distillation_total": len(train_rows),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if test_out:
            (out_dir / "eval_test.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in test_out) + "\n")
        return summary
    finally:
        try:
            service.delete_training_session()
        except Exception:
            pass


def run_tinker_prolific_student(
    train_rows: list[PilotExample],
    val_rows: list[PilotExample],
    test_rows: list[PilotExample],
    out_dir: Path,
    *,
    arm: str = "paired",
    rank: int = 8,
    sft_steps: int = 20,
    grpo_steps: int = 8,
    kl_beta: float = 0.08,
    seed: int = 42,
    export_peft: bool = True,
) -> dict:
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set.")
    import tinker
    from tinker import types

    if arm == "shuffled":
        train_rows = make_shuffled_control(train_rows, seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = make_inkling2_renderer(effort=0.0)
    rng = np.random.default_rng(seed)

    service = tinker.ServiceClient()
    client = service.create_lora_training_client(
        base_model=FREE_MINI_MODEL,
        rank=rank,
        seed=seed,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
    ).result()

    all_datums = _build_sft_datums(renderer, train_rows, types)
    sft_losses = []
    n = len(all_datums)
    for step in range(1, sft_steps + 1):
        idx = rng.choice(n, size=min(32, n), replace=False)
        fb = client.forward_backward([all_datums[int(i)] for i in idx], loss_fn="cross_entropy").result()
        lr_now = 3e-4 * (step / 3.0) if step <= 3 else 3e-4 * 0.5 * (1.0 + np.cos(np.pi * (step - 3) / max(1, sft_steps - 3)))
        client.optim_step(types.AdamParams(learning_rate=max(float(lr_now), 3e-5))).result()
        sft_losses.append(round(_extract_loss(fb), 4))

    sft_ref = client.save_weights_and_get_sampling_client(name=f"prolific-mini-{arm}-sft").result()
    sft_state = str(getattr(client.save_state(name=f"prolific-mini-{arm}-sft-state", overwrite=True).result(), "path", ""))
    eval_val_rows = val_rows or test_rows
    _, sft_val_sum = _eval_batch(sft_ref, renderer, eval_val_rows, types, stop_arg=renderer.stop(), max_workers=8)
    best_val_reward = float(sft_val_sum.get("mean_reward", -1.0))
    best_state = sft_state

    # KL-anchored stratified PPO/GRPO on paired arm
    if arm == "paired" and grpo_steps > 0:
        pools = stratify_pools(train_rows)
        quotas = {c: 3 for c in pools}
        rollout_params = types.SamplingParams(max_tokens=60, temperature=0.95, top_p=0.95, stop=renderer.stop())
        sampler_cur = sft_ref
        for gstep in range(1, grpo_steps + 1):
            prompts = sample_stratified_batch(pools, quotas, rng)
            rl_datums = []
            fail_prompts = []
            for r in prompts:
                p_ids = render_inkling2_prompt_tokens(renderer, r, text_only=False, force_content_text=True)
                resp = sampler_cur.sample(prompt=types.ModelInput.from_ints(p_ids), num_samples=6, sampling_params=rollout_params).result()
                items = []
                for seq in resp.sequences:
                    toks = _extract_tokens(seq)
                    lps = _extract_logprobs(seq)
                    if not toks or len(lps) != len(toks):
                        continue
                    sc = score_phase2_reply(r, _clean_reply(renderer.tokenizer, toks))
                    ref_all = sft_ref.compute_logprobs(types.ModelInput.from_ints(p_ids + toks)).result()
                    ref_lps = [float(x) if x is not None else 0.0 for x in ref_all[len(p_ids) : len(p_ids) + len(toks)]]
                    items.append((p_ids, toks, lps, ref_lps, sc["reward"], sc["action_hit"]))
                if len(items) < 2:
                    continue
                rews = np.asarray([x[4] for x in items], dtype=np.float32)
                if float(rews.std()) < 1e-5:
                    if not any(x[5] for x in items):
                        fail_prompts.append(r)
                    continue
                tok_advs_grp, _ = compute_kl_anchored_advantages(rews, [x[2] for x in items], [x[3] for x in items], kl_beta=kl_beta)
                for (p_ids, c_toks, c_lps, _, _, _), tok_advs in zip(items, tok_advs_grp, strict=True):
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
                client.optim_step(types.AdamParams(learning_rate=3e-5)).result()
            if fail_prompts:
                anc = sample_stratified_batch(pools, {c: 2 for c in pools}, rng) + fail_prompts
                client.forward_backward(_build_sft_datums(renderer, anc, types), loss_fn="cross_entropy").result()
                client.optim_step(types.AdamParams(learning_rate=4e-5)).result()
            sampler_cur = client.save_weights_and_get_sampling_client(name=f"prolific-mini-kl-{gstep}").result()
            if gstep % 2 == 0 or gstep == grpo_steps:
                _, vsum = _eval_batch(sampler_cur, renderer, eval_val_rows, types, stop_arg=renderer.stop(), max_workers=8)
                if float(vsum.get("mean_reward", -1.0)) > best_val_reward:
                    best_val_reward = float(vsum["mean_reward"])
                    best_state = str(getattr(client.save_state(name="prolific-mini-best", overwrite=True).result(), "path", ""))

    # Restore best validation state and run strictly untouched held-out speaker test eval
    if best_state:
        res = service.create_training_client_from_state(best_state)
        client = res.result() if hasattr(res, "result") else res
    final_sampler = client.save_weights_and_get_sampling_client(name=f"prolific-mini-{arm}-final").result()
    test_out, test_sum = _eval_batch(final_sampler, renderer, test_rows, types, stop_arg=renderer.stop(), max_workers=8) if test_rows else ([], {})

    gguf_info = None
    if export_peft and arm == "paired":
        ext_path = str(getattr(client.save_weights_external(name="prolific-mini-paired-r8").result(), "path", ""))
        _download_peft_export(tinker, ext_path, out_dir / "peft")
        gguf_info = convert_tinker_peft_to_gguf(out_dir / "peft", out_dir / "inkling2-mini-prolific-kl-grpo-lora-f16.gguf")

    summary = {
        "platform": "tinker",
        "arm": arm,
        "sft_losses": sft_losses,
        "best_val_reward": best_val_reward,
        "heldout_test_summary": test_sum,
        "gguf_conversion": gguf_info,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if test_out:
        (out_dir / "eval_test.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in test_out) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end Prolific pilot ingestion -> Fireworks Small -> Tinker Mini KL-GRPO pipeline")
    p.add_argument("--pilot-dir", type=Path, default=Path("data/prolific_pilot"))
    p.add_argument("--dataset-dir", type=Path, default=Path("out/prolific_pilot_dataset"))
    p.add_argument("--student", type=Path, default=Path("out/causal_prosody_v3/student.pt"))
    p.add_argument("--out", type=Path, default=Path("out/prolific_policy"))
    p.add_argument("--skip-fireworks", action="store_true")
    p.add_argument("--skip-shuffled", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Run full smoke-test ingestion and verify dataset wiring with zero cloud calls")
    args = p.parse_args()

    if args.dry_run:
        student = args.student if args.student.is_file() else None
        smoke = run_smoke_test(student)
        print(json.dumps({"mode": "dry_run", "smoke_ingest": smoke}, indent=2))
        return

    student = args.student if args.student.is_file() else None
    ingest_summary = ingest_pilot_dir(args.pilot_dir, student, args.dataset_dir)
    train_rows = _load_examples(args.dataset_dir / "train.jsonl")
    val_rows = _load_examples(args.dataset_dir / "validation.jsonl")
    test_rows = _load_examples(args.dataset_dir / "test.jsonl")
    print(json.dumps({"ingest": ingest_summary}, indent=2), flush=True)

    teacher_train_rows = train_rows
    fw_sum = None
    if not args.skip_fireworks:
        fw_out = args.out / "fireworks_small"
        fw_sum = run_fireworks_prolific_teacher(train_rows, val_rows, test_rows, fw_out)
        distill_file = fw_out / "distilled_train.jsonl"
        if distill_file.is_file():
            teacher_train_rows = _load_examples(distill_file)

    mini_paired = run_tinker_prolific_student(teacher_train_rows, val_rows, test_rows, args.out / "tinker_mini_paired", arm="paired")
    mini_shuf = None
    if not args.skip_shuffled:
        mini_shuf = run_tinker_prolific_student(train_rows, val_rows, test_rows, args.out / "tinker_mini_shuffled", arm="shuffled", export_peft=False)

    final = {"ingest": ingest_summary, "fireworks_small": fw_sum, "tinker_mini_paired": mini_paired, "tinker_mini_shuffled": mini_shuf}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()

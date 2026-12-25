from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from inkling_duplex.llm import END, ThinkingStripper
from pilot_dataset import (
    PilotExample,
    build_heldout_eval_rows,
    build_pilot_rows,
    export_jsonl,
    make_inkling2_renderer,
    make_shuffled_control,
    render_inkling2_prompt_tokens,
    render_inkling2_sft_datum_arrays,
)
from tinker_inkling_pilot import _extract_loss, _extract_tokens, score_scheduling_completion

FIREWORKS_SMALL_MODEL = "accounts/fireworks/models/inkling-2-small"
FIREWORKS_SERVERLESS_URL = "https://api.fireworks.ai/training/v1/serverless"
FREE_WINDOW_DEADLINE = "2027-01-07"


def prepare_fireworks_bundle(out_dir: Path, seed: int = 42) -> dict:
    """Export Fireworks free-tier SFT datasets + step-0 & post-SFT eval checklists."""
    rows = build_pilot_rows()
    shuffled = make_shuffled_control(rows, seed=seed)
    eval_rows = build_heldout_eval_rows()

    out_dir.mkdir(parents=True, exist_ok=True)
    export_jsonl(rows, out_dir / "train_paired.jsonl", text_only=False)
    export_jsonl(shuffled, out_dir / "train_shuffled.jsonl", text_only=False)
    export_jsonl(rows, out_dir / "train_text_only.jsonl", text_only=True)
    export_jsonl(eval_rows, out_dir / "eval_heldout.jsonl", text_only=False)

    runbook = {
        "model": FIREWORKS_SMALL_MODEL,
        "training_tier": "free",
        "free_window_ends": FREE_WINDOW_DEADLINE,
        "role": "offline_teacher_and_challenger_only",
        "billing_guards": [
            "Set FIREWORKS_TRAINING_TIER=free and verify training_tier='free' on FiretitanServiceClient.",
            "Only 1 active free run per model/account on spare capacity.",
            "Save a step-0 sampler inside the active run for free baseline sampling (bare base sampling is billable).",
            "Run all held-out evals and teacher distillation rollouts BEFORE closing the free session.",
            "Delete/close the training session cleanly in finally and do not leave paid SMI endpoints deployed.",
        ],
        "files": {
            "paired": str(out_dir / "train_paired.jsonl"),
            "shuffled": str(out_dir / "train_shuffled.jsonl"),
            "text_only": str(out_dir / "train_text_only.jsonl"),
            "eval": str(out_dir / "eval_heldout.jsonl"),
        },
        "counts": {
            "train_paired": len(rows),
            "train_shuffled": len(shuffled),
            "eval_heldout": len(eval_rows),
        },
    }
    (out_dir / "runbook.json").write_text(json.dumps(runbook, indent=2) + "\n")
    return runbook


def _clean_reply(tokenizer, token_ids: list[int]) -> str:
    raw = tokenizer.decode(token_ids)
    if END in raw:
        raw = raw.split(END, 1)[0]
    stripper = ThinkingStripper()
    clean = stripper.feed(raw) + stripper.flush()
    return clean.strip()


def _sample_fw_eval(sampler, renderer, eval_rows: list[PilotExample], sdk, *, text_only: bool = False) -> list[dict]:
    params = sdk.SamplingParams(
        max_tokens=80,
        temperature=0.0,
        stop=[END],
    )
    results = []
    for r in eval_rows:
        prompt_ids = render_inkling2_prompt_tokens(renderer, r, text_only=text_only, force_content_text=True)
        fut = sampler.sample(
            prompt=sdk.ModelInput.from_ints(prompt_ids),
            num_samples=1,
            sampling_params=params,
        )
        resp = fut.result() if hasattr(fut, "result") else fut
        seq = resp.sequences[0]
        reply = _clean_reply(renderer.tokenizer, _extract_tokens(seq))
        results.append(
            {
                "id": r.example_id,
                "condition": r.condition,
                "allowed_action": r.allowed_action,
                "reply": reply,
                "score": round(score_scheduling_completion(r, reply), 3),
                "stop_reason": str(getattr(seq, "stop_reason", "")),
            }
        )
    return results


def run_fireworks_free_sft(args) -> dict:
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise SystemExit("FIREWORKS_API_KEY is not set.")
    import fireworks.training.sdk as sdk

    rows = build_pilot_rows()
    if args.arm == "shuffled":
        rows = make_shuffled_control(rows, seed=args.seed)
    text_only = args.arm == "text_only"
    eval_rows = build_heldout_eval_rows()
    out_dir = args.out / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    service = sdk.FiretitanServiceClient(
        api_key=api_key,
        base_url=FIREWORKS_SERVERLESS_URL,
    )
    summary: dict = {
        "model": args.model,
        "training_tier": "free",
        "arm": args.arm,
        "rank": args.rank,
        "steps": args.steps,
        "lr": args.lr,
    }
    try:
        print(f"Fireworks: creating free-tier LoRA session on {args.model} (rank={args.rank})...", flush=True)
        client = service.create_lora_training_client(
            base_model=args.model,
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
        renderer = make_inkling2_renderer(effort=0.0)

        # Step-0 sampler INSIDE active free session for free baseline comparison
        print("Fireworks: saving step-0 sampler and running free baseline eval...", flush=True)
        s0_saved = client.save_weights_for_sampler(name=f"s2s-{args.arm}-step0").result()
        s0_path = str(getattr(s0_saved, "path", s0_saved))
        s0_sampler = service.create_sampling_client(model_path=s0_path, training_client=client)
        step0_eval = _sample_fw_eval(s0_sampler, renderer, eval_rows, sdk, text_only=text_only)
        print("Fireworks step-0 eval:", json.dumps(step0_eval, indent=2), flush=True)

        datums = []
        for r in rows:
            inp_ids, tgt_ids, weights = render_inkling2_sft_datum_arrays(renderer, r, text_only=text_only)
            datums.append(
                sdk.Datum(
                    model_input=sdk.ModelInput.from_ints(inp_ids),
                    loss_fn_inputs={
                        "target_tokens": sdk.TensorData.from_numpy(np.asarray(tgt_ids, dtype="int64")),
                        "weights": sdk.TensorData.from_numpy(np.asarray(weights, dtype="float32")),
                    },
                )
            )

        losses = []
        for step in range(1, args.steps + 1):
            fb = client.forward_backward(datums, loss_fn="cross_entropy").result()
            client.optim_step(sdk.AdamParams(learning_rate=args.lr)).result()
            step_loss = _extract_loss(fb)
            losses.append(round(step_loss, 5))
            print(f"fireworks step {step:02d}/{args.steps} loss={step_loss:.4f} metrics={getattr(fb, 'metrics', {})}", flush=True)

        # Post-SFT sampler + held-out eval BEFORE closing the free session!
        print("Fireworks: saving final sampler and running in-session post-SFT eval...", flush=True)
        s1_saved = client.save_weights_for_sampler(name=f"s2s-{args.arm}-final").result()
        s1_path = str(getattr(s1_saved, "path", s1_saved))
        s1_sampler = service.create_sampling_client(model_path=s1_path, training_client=client)
        final_eval = _sample_fw_eval(s1_sampler, renderer, eval_rows, sdk, text_only=text_only)
        print("Fireworks final eval:", json.dumps(final_eval, indent=2), flush=True)

        state_saved = client.save_state(name=f"s2s-{args.arm}-state").result()
        state_path = str(getattr(state_saved, "path", state_saved))

        summary.update(
            {
                "losses": losses,
                "step0_sampler": s0_path,
                "final_sampler": s1_path,
                "state_checkpoint": state_path,
                "step0_eval": step0_eval,
                "final_eval": final_eval,
                "step0_mean_score": round(float(np.mean([x["score"] for x in step0_eval])), 3),
                "final_mean_score": round(float(np.mean([x["score"] for x in final_eval])), 3),
            }
        )
        (out_dir / "fireworks_run.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        try:
            service.delete_training_session()
            print("Fireworks: closed training session cleanly.", flush=True)
        except Exception as exc:
            print(f"Fireworks session cleanup note: {exc}", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description="Prepare and run Fireworks free Inkling 2 Small SFT teacher")
    p.add_argument("--model", default=FIREWORKS_SMALL_MODEL)
    p.add_argument("--arm", choices=["paired", "shuffled", "text_only"], default="paired")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", type=Path, default=Path("out/fireworks_small"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check-env", action="store_true", help="Verify FIREWORKS_API_KEY and FIREWORKS_TRAINING_TIER=free")
    p.add_argument("--run", action="store_true", help="Execute live free-tier SFT + in-session eval on Fireworks")
    args = p.parse_args()

    bundle = prepare_fireworks_bundle(args.out, seed=args.seed)
    if args.run:
        res = run_fireworks_free_sft(args)
        print(json.dumps(res, indent=2))
        return
    if args.check_env:
        tier = os.environ.get("FIREWORKS_TRAINING_TIER", "")
        has_key = bool(os.environ.get("FIREWORKS_API_KEY"))
        bundle["env_check"] = {
            "FIREWORKS_API_KEY_set": has_key,
            "FIREWORKS_TRAINING_TIER": tier,
            "ready_for_free_run": has_key and tier == "free",
        }
    print(json.dumps(bundle, indent=2))


if __name__ == "__main__":
    main()

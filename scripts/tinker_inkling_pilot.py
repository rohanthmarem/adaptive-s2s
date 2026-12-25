from __future__ import annotations

import argparse
import json
import os
import re
import tarfile
from pathlib import Path

import httpx
import numpy as np

from inkling_duplex.llm import END, ThinkingStripper
from pilot_dataset import (
    BANNED_PATRONIZING,
    UNSAFE_BOOKING,
    PilotExample,
    build_heldout_eval_rows,
    build_pilot_rows,
    make_inkling2_renderer,
    make_shuffled_control,
    render_inkling2_prompt_tokens,
    render_inkling2_sft_datum_arrays,
)

FREE_MINI_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
CLARIFY_RE = re.compile(r"\?|or would|another day|better|bandwidth|comfortable|splitting|actually work", re.IGNORECASE)
HOLD_RE = re.compile(r"\b(hold off|skip|won't book|not booking|wait until)\b", re.IGNORECASE)


def score_scheduling_completion(example: PilotExample, completion: str) -> float:
    """Verifiable reward for scorable tentative-scheduling GRPO (strictly post-SFT)."""
    reward = 0.0
    if BANNED_PATRONIZING.search(completion):
        reward -= 1.0
    if example.condition != "invariant_confirm" and UNSAFE_BOOKING.search(completion):
        reward -= 1.0
    if len(completion.split()) > 40 or not completion.strip():
        reward -= 0.5

    asks_clarify = bool(CLARIFY_RE.search(completion))
    holds = bool(HOLD_RE.search(completion))
    if example.allowed_action == "clarify":
        reward += 1.0 if asks_clarify else -0.5
    elif example.allowed_action == "hold":
        reward += 1.0 if holds else -0.5
    elif example.allowed_action in ("confirm_soft", "neutral_direct"):
        reward += 1.0 if (not asks_clarify and not holds) else -0.3
    return float(reward)


def build_arm_rows(arm: str, seed: int) -> tuple[list[PilotExample], bool]:
    rows = build_pilot_rows()
    if arm == "paired":
        return rows, False
    if arm == "shuffled":
        return make_shuffled_control(rows, seed=seed), False
    if arm == "text_only":
        return rows, True
    raise ValueError(f"Unknown arm: {arm}")


def _extract_tokens(seq) -> list[int]:
    if hasattr(seq, "tokens") and seq.tokens is not None:
        return list(seq.tokens)
    if getattr(seq, "tokens_np", None) is not None:
        return [int(x) for x in seq.tokens_np.tolist()]
    return list(getattr(seq, "_tokens_list", []) or [])


def _extract_loss(fb) -> float:
    metrics = getattr(fb, "metrics", None) or {}
    for key in ("loss:sum", "loss:mean", "loss", "cross_entropy"):
        if key in metrics:
            return float(metrics[key])
    # Fallback: compute mean NLL from per-datum logprobs if present
    outs = getattr(fb, "loss_fn_outputs", None) or []
    vals = []
    for item in outs:
        lp = item.get("logprobs") if isinstance(item, dict) else getattr(item, "logprobs", None)
        if lp is not None:
            arr = lp.to_numpy() if hasattr(lp, "to_numpy") else np.asarray(lp, dtype=np.float32)
            vals.append(float(-arr.mean()))
    return float(np.mean(vals)) if vals else float("nan")


def _clean_reply(tokenizer, token_ids: list[int]) -> str:
    raw = tokenizer.decode(token_ids)
    if END in raw:
        raw = raw.split(END, 1)[0]
    stripper = ThinkingStripper()
    clean = stripper.feed(raw) + stripper.flush()
    return clean.strip()


def _sample_eval(sampler, renderer, eval_rows: list[PilotExample], types_mod, *, text_only: bool = False) -> list[dict]:
    params = types_mod.SamplingParams(
        max_tokens=80,
        temperature=0.0,
        stop=renderer.stop(),
    )
    results = []
    for r in eval_rows:
        prompt_ids = render_inkling2_prompt_tokens(renderer, r, text_only=text_only, force_content_text=True)
        resp = sampler.sample(
            prompt=types_mod.ModelInput.from_ints(prompt_ids),
            num_samples=1,
            sampling_params=params,
        ).result()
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


def _download_peft_export(tinker_mod, sampler_path: str, peft_dir: Path) -> dict:
    rest = tinker_mod.RestClient()
    ext = rest.get_external_weights_urls(sampler_path).result()
    peft_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    urls = getattr(ext, "urls", None) or {}
    items = urls.items() if isinstance(urls, dict) else [(f"artifact_{i}", u) for i, u in enumerate(urls)]
    with httpx.Client(timeout=300, follow_redirects=True) as client:
        for name, url in items:
            target_name = Path(str(name)).name or "weights.tar"
            dest = peft_dir / target_name
            with client.stream("GET", str(url)) as resp:
                resp.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
            downloaded.append(str(dest))
            if tarfile.is_tarfile(dest):
                with tarfile.open(dest, "r:*") as tf:
                    tf.extractall(peft_dir)
    files = sorted(str(p.relative_to(peft_dir)) for p in peft_dir.rglob("*") if p.is_file())
    return {"sampler_path": sampler_path, "peft_dir": str(peft_dir), "files": files}


def dry_run_verify(rows: list[PilotExample], eval_rows: list[PilotExample], text_only: bool, out_dir: Path) -> dict:
    """Verify prompt rendering, cache prefix invariance, and reward checks with zero API calls."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for r in rows:
        prompt, completion = r.render_inkling(text_only=text_only)
        assert prompt.endswith("<|message_model|><|content_text|>")
        assert "Thinking effort level: 0" in prompt
        assert completion.endswith("<|end_message|>")
        rendered.append({"id": r.example_id, "condition": r.condition, "prompt": prompt, "completion": completion})

    firm_p, _ = eval_rows[0].render_inkling(text_only=False)
    trail_p, _ = eval_rows[1].render_inkling(text_only=False)
    shared_prefix = '"Friday works"'
    assert firm_p[: firm_p.index(shared_prefix) + len(shared_prefix)] == trail_p[: trail_p.index(shared_prefix) + len(shared_prefix)]

    firm_good = score_scheduling_completion(eval_rows[0], eval_rows[0].target_reply)
    firm_swapped = score_scheduling_completion(eval_rows[0], eval_rows[1].target_reply)
    trail_good = score_scheduling_completion(eval_rows[1], eval_rows[1].target_reply)
    trail_swapped = score_scheduling_completion(eval_rows[1], eval_rows[0].target_reply)
    patronizing_pen = score_scheduling_completion(eval_rows[1], "You sound anxious, don't worry! Would another day work?")
    assert firm_good > firm_swapped
    assert trail_good > trail_swapped
    assert patronizing_pen < trail_good

    manifest = {
        "mode": "dry_run",
        "model": FREE_MINI_MODEL,
        "lora_config": {"rank": 8, "train_attn": True, "train_mlp": False, "train_unembed": False},
        "train_rows": len(rows),
        "eval_rows": len(eval_rows),
        "text_only": text_only,
        "prefix_cache_aligned": True,
        "reward_sanity": {
            "firm_good": firm_good,
            "firm_swapped": firm_swapped,
            "trail_good": trail_good,
            "trail_swapped": trail_swapped,
            "patronizing_penalty": patronizing_pen,
        },
    }
    (out_dir / "pilot_rendered.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rendered) + "\n")
    (out_dir / "dry_run_summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run_tinker_sft(args, rows: list[PilotExample], eval_rows: list[PilotExample], text_only: bool, out_dir: Path) -> dict:
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set. Run with --dry-run to validate locally or export TINKER_API_KEY.")
    import tinker
    from tinker import types

    out_dir.mkdir(parents=True, exist_ok=True)
    service = tinker.ServiceClient()
    client = service.create_lora_training_client(
        base_model=args.model,
        rank=args.rank,
        seed=args.seed,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
    ).result()
    renderer = make_inkling2_renderer(effort=0.0)

    # Step-0 baseline eval on held-out contrast pairs BEFORE any gradient step
    print("Tinker: sampling step-0 baseline...", flush=True)
    s0 = client.save_weights_and_get_sampling_client(name=f"inkling2-mini-{args.arm}-r{args.rank}-step0").result()
    step0_eval = _sample_eval(s0, renderer, eval_rows, types, text_only=text_only)
    print("Tinker step-0 eval:", json.dumps(step0_eval, indent=2), flush=True)

    datums = []
    for r in rows:
        inp_ids, tgt_ids, weights = render_inkling2_sft_datum_arrays(renderer, r, text_only=text_only)
        datums.append(
            types.Datum(
                model_input=types.ModelInput.from_ints(inp_ids),
                loss_fn_inputs={
                    "target_tokens": types.TensorData.from_numpy(np.asarray(tgt_ids, dtype="int64")),
                    "weights": types.TensorData.from_numpy(np.asarray(weights, dtype="float32")),
                },
            )
        )

    losses = []
    for step in range(1, args.steps + 1):
        fb = client.forward_backward(datums, loss_fn="cross_entropy").result()
        client.optim_step(types.AdamParams(learning_rate=args.lr)).result()
        step_loss = _extract_loss(fb)
        losses.append(round(step_loss, 5))
        print(f"tinker step {step:02d}/{args.steps} loss={step_loss:.4f} metrics={getattr(fb, 'metrics', {})}", flush=True)

    print("Tinker: sampling post-SFT checkpoint...", flush=True)
    s1 = client.save_weights_and_get_sampling_client(name=f"inkling2-mini-{args.arm}-r{args.rank}-final").result()
    final_eval = _sample_eval(s1, renderer, eval_rows, types, text_only=text_only)
    print("Tinker final eval:", json.dumps(final_eval, indent=2), flush=True)

    saved = client.save_weights_for_sampler(name=f"inkling2-mini-{args.arm}-r{args.rank}-export").result()
    sampler_path = str(getattr(saved, "path", saved))
    state_saved = client.save_state(name=f"inkling2-mini-{args.arm}-r{args.rank}-state", overwrite=True).result()
    state_path = str(getattr(state_saved, "path", state_saved))
    export_info = None
    if args.export_peft:
        ext_saved = client.save_weights_external(name=f"inkling2-mini-{args.arm}-r{args.rank}-peft").result()
        ext_path = str(getattr(ext_saved, "path", ext_saved))
        print(f"Tinker: downloading external PEFT export from {ext_path}...", flush=True)
        try:
            export_info = _download_peft_export(tinker, ext_path, out_dir / "peft")
        except Exception as exc:
            export_info = {"external_path": ext_path, "error": str(exc)}

    summary = {
        "model": args.model,
        "arm": args.arm,
        "rank": args.rank,
        "lora_config": {"rank": args.rank, "train_attn": True, "train_mlp": False, "train_unembed": False},
        "steps": args.steps,
        "lr": args.lr,
        "losses": losses,
        "step0_eval": step0_eval,
        "final_eval": final_eval,
        "step0_mean_score": round(float(np.mean([x["score"] for x in step0_eval])), 3),
        "final_mean_score": round(float(np.mean([x["score"] for x in final_eval])), 3),
        "sampler_checkpoint": sampler_path,
        "state_checkpoint": state_path,
        "peft_export": export_info,
    }
    (out_dir / "tinker_run.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description="Day-1 Tinker Inkling 2 Mini attention-LoRA pilot (free tier)")
    p.add_argument("--model", default=FREE_MINI_MODEL)
    p.add_argument("--arm", choices=["paired", "shuffled", "text_only"], default="paired")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("out/tinker_pilot"))
    p.add_argument("--export-peft", action="store_true", help="Download exported PEFT LoRA checkpoint locally")
    p.add_argument("--dry-run", action="store_true", help="Verify rendering, prefix alignment, and rewards locally")
    args = p.parse_args()

    rows, text_only = build_arm_rows(args.arm, args.seed)
    eval_rows = build_heldout_eval_rows()
    out_dir = args.out / args.arm
    if args.dry_run:
        res = dry_run_verify(rows, eval_rows, text_only, out_dir)
        print(json.dumps(res, indent=2))
        return
    res = run_tinker_sft(args, rows, eval_rows, text_only, out_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

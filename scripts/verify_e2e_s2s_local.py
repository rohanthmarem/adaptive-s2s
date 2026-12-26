from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
import soxr

from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, CausalProsodyAnalyzer
from adaptive_s2s.delivery_model import RATE
from inkling_duplex.engine import DuplexEngine, Settings
from inkling_duplex.llm import Inkling, Turn, render_prompt
from inkling_duplex.speech import (
    OUTPUT_RATE,
    EnergyVoiceActivity,
    KokoroOnnxVoice,
    StaticTurnEnd,
    WhisperWordRecognizer,
)
from local_gpu import local_server
from phase4_emotion_dataset import PHASE4_HELDOUT_PROMPTS, build_phase4_datasets, score_phase4_reply, summarize_phase4_eval
from phase5_dataset import verify_ranking_clips
from verify_inkling_lora_gguf import verify_server_parity

DEFAULT_SERVER_BIN = Path.home() / "inkling-work/llama.cpp/build/bin/llama-server"


def _find_cached_gguf(filename: str = "Inkling-2-Mini-UD-Q4_K_M.gguf") -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download("unsloth/Inkling-2-Mini-GGUF", filename, local_files_only=True))


def _wait_server(url: str, proc, timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {proc.returncode} before becoming ready")
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy at {url} within {timeout_s}s")


def _load_audio_16k(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != RATE:
        x = soxr.resample(x, sr, RATE).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def run_e2e_verification(args) -> dict:
    if not args.student.is_file():
        raise FileNotFoundError(args.student)
    use_rank = args.ranking_only or args.student.resolve() == DEFAULT_CAUSAL_MODEL.resolve()
    ranking_clips = verify_ranking_clips(args.student, affect_path=args.affect_encoder) if use_rank else []
    base_gguf = Path(args.base_gguf) if args.base_gguf else _find_cached_gguf()
    lora_gguf = Path(args.lora_gguf)
    assert base_gguf.is_file(), f"Missing base GGUF: {base_gguf}"
    assert lora_gguf.is_file(), f"Missing LoRA GGUF: {lora_gguf}"
    assert args.server_bin.is_file(), f"Missing llama-server binary: {args.server_bin}"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    server_url = f"http://127.0.0.1:{args.port}"
    log_path = out_dir / "llama_server.log"

    cmd = [
        str(args.server_bin),
        "-m",
        str(base_gguf),
        "--lora",
        str(lora_gguf),
        "--lora-init-without-apply",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "-c",
        "2048",
        "-np",
        "1",
        "-ngl",
        "999",
        "--special",
        "--sleep-idle-seconds",
        "600",
    ]
    print(f"[E2E] Launching llama-server on {server_url} with base={base_gguf.name} + lora={lora_gguf.name}...", flush=True)
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", args.port))
    with local_server(cmd, log_path) as proc:
        _wait_server(server_url, proc, timeout_s=150.0)
        print("[E2E] llama-server is healthy!", flush=True)

        # 1. Exact LoRA ON vs OFF logit parity & zero reload drift
        parity = None
        if not args.ranking_only:
            parity = verify_server_parity(server_url, lora_id=0)
            print("[E2E] LoRA parity:", json.dumps(parity, indent=2), flush=True)

        def _set_lora_scale(scale: float) -> None:
            r = httpx.post(f"{server_url}/lora-adapters", json=[{"id": 0, "scale": scale}], timeout=30.0)
            r.raise_for_status()

        # 2. Optional Local GGUF LoRA OFF vs LoRA ON text eval on unseen multi-emotion benchmark
        local_eval = {}
        v4_dir = Path(args.v4_dir)
        if not args.ranking_only and not args.skip_text_eval and (v4_dir / "test_cues.jsonl").is_file() and (v4_dir / "oof_train_cues.jsonl").is_file():
            _, eval_rows, _ = build_phase4_datasets(v4_dir=v4_dir, seed=42)
            if args.max_eval > 0 and args.max_eval < len(eval_rows):
                # Stratified selection covering 4-way emotions + sarcasm + fearful/surprised + firm/hesitant + all controls
                by_c: dict[str, list] = {}
                for r in eval_rows:
                    by_c.setdefault(r.condition, []).append(r)
                eval_sub = []
                # Pick first 3 full 4-way groups (12 items) + 2 from every other condition
                first_groups = {"ev_t37", "ev_t38", "ev_t40"}
                for r in eval_rows:
                    if r.group_id in first_groups:
                        eval_sub.append(r)
                seen = {r.example_id for r in eval_sub}
                for cond in ("sarcastic", "fearful", "surprised", "firm", "hesitant", "invariant_confirm", "invariant_hold", "missing_evidence", "factual_invariant"):
                    for r in by_c.get(cond, [])[:2]:
                        if r.example_id not in seen:
                            eval_sub.append(r)
                            seen.add(r.example_id)
                eval_sub = eval_sub[: args.max_eval]
            else:
                eval_sub = eval_rows
            # Sort by (system, group_id) so llama-server KV prompt cache hits ~90% across adjacent turns!
            eval_sub = sorted(eval_sub, key=lambda r: (r.system, r.group_id, r.condition))
            for mode_name, scale in (("base_lora_off", 0.0), ("adapted_lora_on", 1.0)):
                _set_lora_scale(scale)
                llm = Inkling(server_url, max_tokens=56, temperature=0.0, slot=0, ban_thinking=True)
                outs = []
                ttfts = []
                for idx_i, r in enumerate(eval_sub, 1):
                    turns = [Turn(h["role"], h["text"]) for h in r.history] + [Turn("user", r.user_text, cue_suffix=r.cue_suffix)]
                    prompt = render_prompt(r.system, turns, effort=0.0, think=False)
                    t0 = time.perf_counter()
                    reply = llm.complete(prompt)
                    dt = time.perf_counter() - t0
                    ttfts.append(dt)
                    sc = score_phase4_reply(r, reply)
                    outs.append({"id": r.example_id, "condition": r.condition, "cue_suffix": r.cue_suffix, "reply": reply, **sc})
                    print(f"[E2E {mode_name}] {idx_i:02d}/{len(eval_sub)} {r.condition:17s} hit={str(sc['action_hit']):5s} ({dt:.2f}s) -> {reply[:70]}", flush=True)
                summary = summarize_phase4_eval(eval_sub, outs)
                summary["mean_reply_s"] = round(float(np.mean(ttfts)), 3)
                local_eval[mode_name] = summary
                (out_dir / f"local_eval_{mode_name}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in outs) + "\n")
                print(f"[E2E] Local {mode_name}:", json.dumps(summary, indent=2), flush=True)

        print("[E2E] Running held-out speech through Whisper, prosody, Inkling and Kokoro", flush=True)
        recognizer = WhisperWordRecognizer(model_name="base.en", align_ctc=False)
        voice = KokoroOnnxVoice(voice="af_heart", speed=1.0)
        vad = EnergyVoiceActivity()
        turn_end = StaticTurnEnd()
        prosody = CausalProsodyAnalyzer.from_checkpoint(args.student, affect_path=args.affect_encoder)
        sys_prompt = Settings(use_prosody=True).system if args.ranking_only else PHASE4_HELDOUT_PROMPTS["p4_held_a"]

        # Pick a single held-out CREMA-D speaker saying the EXACT same sentence in 5-6 real emotions!
        demo_clips = []
        if not args.ranking_only and (v4_dir / "test_cues.jsonl").is_file():
            test_recs = [json.loads(l) for l in (v4_dir / "test_cues.jsonl").read_text().splitlines() if l.strip()]
            by_ss = {}
            for r in test_recs:
                if r["corpus"] == "cremad" and r["evidence"] == "good" and r["modal_human_label"] == r["label"] and r["human_agree_acted"] >= 0.50:
                    by_ss.setdefault((r["speaker"], r["sentence_code"]), {})[r["label"]] = r
            # Pick speaker+sentence with the most distinct human-majority emotions (neutral, happy, sad, angry, fearful, disgusted)
            best_key, best_map = max(by_ss.items(), key=lambda kv: (len(kv[1]), sum(k in kv[1] for k in ("happy", "sad", "angry", "fearful", "neutral"))))
            for emo in ("neutral", "happy", "sad", "angry", "fearful", "disgusted"):
                if emo in best_map:
                    demo_clips.append(best_map[emo])

        demo_clips.extend(ranking_clips)
        if not demo_clips:
            raise RuntimeError("No audio available for verification")
        demo_results = []
        llm = Inkling(server_url, max_tokens=56, temperature=0.0, slot=0, ban_thinking=True)

        # Match a natural prior question to the chosen CREMA-D sentence so the conversation feels grounded!
        sent_to_prior = {
            "IOM": "Hey, are you going to make it in time?",
            "IEO": "Wait, what time is it already?",
            "TIE": "Hold on, is that really how the meeting went down?",
            "IWW": "Did you see the email they just sent everyone?",
            "ITH": "Are you free later this afternoon?",
            "DFA": "Are you heading outside right now?",
            "MTI": "Any idea what the weather is doing tomorrow?",
        }
        chosen_code = demo_clips[0]["sentence_code"] if demo_clips else ""
        prior_context = [
            Turn("assistant", sent_to_prior.get(chosen_code, "Hey, how did things go earlier?")),
        ]
        # First run all LoRA ON audio demos (maximizing KV cache reuse), then LoRA OFF comparison replies!
        _set_lora_scale(1.0)
        cached_prompts = []
        for clip in demo_clips:
            wav_in = _load_audio_16k(Path(clip["path"]))
            # Add 0.45s trailing silence so EnergyVAD + DuplexEngine endpoints cleanly
            turn_audio = np.concatenate([wav_in, np.zeros(int(0.45 * RATE), dtype=np.float32)])

            prosody.reset()
            t0 = time.perf_counter()
            words = recognizer.words(wav_in)
            asr_ms = (time.perf_counter() - t0) * 1000.0
            asr_text = " ".join(w for w, _, _ in words).strip() or recognizer.transcribe(wav_in)

            t1 = time.perf_counter()
            tp = prosody.analyze(wav_in, asr_text, words)
            pros_ms = (time.perf_counter() - t1) * 1000.0

            context = [] if "rank_probe" in clip else prior_context
            turns = context + [Turn("user", asr_text, cue_suffix=tp.formatted)]
            prompt = render_prompt(sys_prompt, turns, effort=0.0, think=False)
            if tp.formatted not in prompt:
                raise RuntimeError("Prosody was dropped from the prompt")
            t2 = time.perf_counter()
            reply_on = llm.complete(prompt)
            llm_ms = (time.perf_counter() - t2) * 1000.0

            t3 = time.perf_counter()
            audio_out = voice.synthesize(reply_on, style=tp.style)
            if not reply_on.strip() or not np.isfinite(audio_out).all() or not np.any(audio_out):
                raise RuntimeError(f"Empty reply or invalid waveform for {clip['path']}")
            tts_ms = (time.perf_counter() - t3) * 1000.0

            in_copy = out_dir / f"in_{clip['speaker']}_{clip['sentence_code']}_{clip['label']}.wav"
            out_wav = out_dir / f"out_{clip['speaker']}_{clip['sentence_code']}_{clip['label']}.wav"
            sf.write(in_copy, wav_in, RATE)
            sf.write(out_wav, audio_out, OUTPUT_RATE)

            # Also verify DuplexEngine full turn loop once on the first clip
            if not demo_results:
                prosody.reset()
                engine = DuplexEngine(
                    recognizer=recognizer,
                    vad=vad,
                    turn_end=turn_end,
                    voice=voice,
                    llm=llm,
                    settings=Settings(system=sys_prompt, use_prosody=True, end_silence_s=0.55),
                    prosody=prosody,
                )
                eng_res = engine.run(turn_audio, history=list(context), tail_s=0.6, drain=True)
                if not eng_res.replies or not np.any(eng_res.output) or not np.isfinite(eng_res.output).all():
                    raise RuntimeError("DuplexEngine produced no valid speech")
                first_audio = eng_res.replies[0].first_audio_at
                start = max(0, int((first_audio - 0.1) * OUTPUT_RATE))
                sf.write(out_dir / "duplex_engine_turn.wav", eng_res.output[start:], OUTPUT_RATE)
                engine_check = {
                    "cue_suffix": eng_res.replies[0].cue_suffix,
                    "endpoint_to_audio_s": round(first_audio - eng_res.replies[0].endpoint_at, 3),
                }

            cached_prompts.append(prompt)
            demo_results.append(
                {
                    "speaker": clip["speaker"],
                    "sentence_code": clip["sentence_code"],
                    "corpus": clip["corpus"],
                    "true_emotion": None if "rank_probe" in clip else clip["label"],
                    "rank_probe": clip.get("rank_probe"),
                    "ranking_logits": tp.ranking_logits,
                    "hesitation_score": tp.hesitation_score,
                    "urgency_score": tp.urgency_score,
                    "human_agree": clip["human_agree_acted"],
                    "asr_text": asr_text,
                    "cue_suffix": tp.formatted,
                    "style_directive": tp.style.__dict__,
                    "reply_base_lora_off": None,
                    "reply_adapted_lora_on": reply_on,
                    "latency_ms": {
                        "asr": round(asr_ms, 1),
                        "prosody": round(pros_ms, 1),
                        "llm_total": round(llm_ms, 1),
                        "kokoro_tts": round(tts_ms, 1),
                        "e2e_total": round(asr_ms + pros_ms + llm_ms + tts_ms, 1),
                    },
                    "input_wav": str(in_copy),
                    "output_wav": str(out_wav),
                }
            )
            print(f"[E2E Audio] {clip['label']:9s} cue={tp.formatted} -> {reply_on} (asr={asr_ms:.0f}ms pros={pros_ms:.1f}ms llm={llm_ms:.0f}ms tts={tts_ms:.0f}ms)", flush=True)

        if not args.ranking_only:
            _set_lora_scale(0.0)
            for rec, prompt in zip(demo_results, cached_prompts, strict=True):
                rec["reply_base_lora_off"] = llm.complete(prompt)
            _set_lora_scale(1.0)

        report = {
            "base_gguf": str(base_gguf),
            "lora_gguf": str(lora_gguf),
            "student_ckpt": str(args.student),
            "affect_encoder": str(args.affect_encoder) if args.affect_encoder else None,
            "server_parity": parity,
            "duplex_engine": engine_check,
            "local_eval": local_eval,
            "live_e2e_audio_demos": demo_results,
        }
        (out_dir / "e2e_report.json").write_text(json.dumps(report, indent=2) + "\n")
        for clip in demo_results:
            axis = clip["rank_probe"]
            if axis and f"{axis}=high" not in clip["cue_suffix"]:
                raise RuntimeError(f"Whisper timing did not preserve {axis} for {clip['sentence_code']}")
        return report


def main() -> None:
    p = argparse.ArgumentParser(description="Verify live local Inkling-2-Mini GGUF + LoRA parity and E2E S2S multi-emotion audio")
    p.add_argument("--server-bin", type=Path, default=DEFAULT_SERVER_BIN)
    p.add_argument("--base-gguf", type=Path, default=None)
    p.add_argument("--lora-gguf", type=Path, required=True)
    p.add_argument("--affect-encoder", type=Path)
    p.add_argument("--student", type=Path, default=DEFAULT_CAUSAL_MODEL)
    p.add_argument("--ranking-only", action="store_true", help="Run AMI/SBC audio with LoRA on and skip the separate comparison suites")
    p.add_argument("--v4-dir", type=Path, default=Path("out/causal_prosody_v4"))
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--max-eval", type=int, default=110)
    p.add_argument("--skip-text-eval", action="store_true")
    p.add_argument("--out", type=Path, default=Path("out/e2e_s2s_demo"))
    args = p.parse_args()

    res = run_e2e_verification(args)
    print(json.dumps({"demos": len(res["live_e2e_audio_demos"]), "local_eval_keys": list(res["local_eval"].keys())}, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _extra in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "out/encoder_v6/apple_inference/lib"):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import numpy as np
import soundfile as sf

from inkling_duplex.first_sentence import FirstSentence, native_sentences
from scripts import v6_reply_lora_g8_late as g8late
from scripts.decode_d59.dispatch import Boundary, split_at

INPUT_RATE = 16000
OUTPUT_RATE = 24000

DEFAULT_PLAN = Path("experiments/encoder_v6/reply_lora_late16_cmd_v2_plan.json")
DEFAULT_CHECKPOINT = Path(
    "out/encoder_v6/reply_lora_late16_cmd_v2/jobs/2a9fc323b3e1414fb945749f7b55cd05/late16.pt"
)
DEFAULT_KOKORO_MODEL = Path("out/encoder_v6/verified_synthesis/kokoro-v1.0.onnx")
DEFAULT_KOKORO_VOICES = Path("out/encoder_v6/verified_synthesis/voices-v1.0.bin")

SYSTEM_PROMPT = (
    "You are a warm, natural voice assistant. Listen closely to both the speaker's words and how "
    "they sound. Explicit words always override delivery cues. Never label emotions or sound "
    "patronizing. If the speaker asks for a personal or private detail you do not have, say so "
    "naturally without guessing. Reply in one or two short spoken sentences."
)


def load_wave_16k(path):
    wave, rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != INPUT_RATE:
        try:
            import soxr

            wave = soxr.resample(wave, rate, INPUT_RATE).astype(np.float32)
        except ModuleNotFoundError:
            n_out = max(1, int(round(len(wave) * INPUT_RATE / rate)))
            xp = np.linspace(0.0, 1.0, len(wave), endpoint=False)
            x = np.linspace(0.0, 1.0, n_out, endpoint=False)
            wave = np.interp(x, xp, wave).astype(np.float32)
    usable = (len(wave) // 1280) * 1280
    if usable < 1280 or not np.isfinite(wave).all():
        raise ValueError(f"Expected >=80 ms finite speech: {path}")
    return np.ascontiguousarray(wave[:usable], dtype=np.float32)


def pack_late16_slots(listener_model, wave, mode="audio"):
    import torch

    turn = listener_model.stream()
    for start in range(0, len(wave), 1280):
        turn.push(wave[start : start + 1280])
    ticks = turn.bridge_ticks()
    h = ticks.hidden.detach().cpu().numpy().astype(np.float32)
    e = ticks.energy.detach().cpu().numpy().astype(np.float32)
    q = ticks.quality.detach().cpu().numpy().astype(np.float32)
    n_slots = (len(h) + 3) // 4
    slots, valid = g8late.pack_bridge_ticks(h, e, q, n_slots)
    if mode == "timing":
        slots[:, :8] = 0.0
    return torch.from_numpy(slots[None, valid])


def split_clause_pieces(text, prefix):
    parts = native_sentences(text)
    if not parts:
        return (text.strip(),) if text.strip() else ()
    if prefix is not None:
        head = split_at(parts[0], prefix)
        if head is not None and len(head[1].split()) >= 4 and prefix.rstrip().endswith((".", "!", "?", ";", ":", "—")):
            return (*head, *parts[1:])
    return tuple(parts)


def stream_generate_with_clause(decoder, prompt, pad, stops, limit, vocab, features, on_first_clause=None):
    import mlx.core as mx

    t0 = perf_counter()
    ids, embeddings = decoder.prefix(prompt, pad, **features)
    cache = decoder.text.make_cache()
    boundary = Boundary(vocab)
    detector = FirstSentence(vocab)
    natural = None
    first_clause_text = None
    first_clause_ms = None
    first_token_ms = None
    tokens = []
    stop_set = set(stops)

    try:
        last = None
        for step_idx in range(limit):
            if last is None:
                logits = decoder.advance(ids, cache, embeddings)
            else:
                logits = decoder.advance(mx.array([[last]], dtype=mx.int32), cache)
            choice = mx.argmax(logits, axis=-1)
            valid = mx.all(mx.isfinite(logits))
            mx.eval(choice, valid)
            if not valid.item():
                raise FloatingPointError("Non-finite logits")
            last = int(choice.item())
            if step_idx == 0:
                first_token_ms = (perf_counter() - t0) * 1000.0
            tokens.append(last)
            if last in stop_set:
                break
            if natural is None:
                natural = detector.observe(last)
            prop = boundary.observe(last, natural)
            if first_clause_text is None:
                candidate = prop.sentence if prop is not None else (natural.sentence if natural is not None else None)
                if candidate is not None:
                    first_clause_text = candidate
                    first_clause_ms = (perf_counter() - t0) * 1000.0
                    if on_first_clause is not None:
                        on_first_clause(first_clause_text)
    finally:
        detector.cancel()
        boundary.reader.cancel()

    total_ms = (perf_counter() - t0) * 1000.0
    from scripts import v6_reply as reply

    decoded = reply.decode(vocab, tokens, stops)
    pieces = split_clause_pieces(decoded["text"], first_clause_text)
    return {
        "tokens": tokens,
        "text": decoded["text"],
        "speakable": decoded["speakable"],
        "limited": decoded["limited"],
        "first_clause": first_clause_text,
        "pieces": list(pieces),
        "first_token_ms": first_token_ms,
        "first_clause_ms": first_clause_ms,
        "total_decode_ms": total_ms,
    }


def synthesize_streaming(voice, decoder_call, first_clause_enabled=True):
    t_start = perf_counter()
    first_audio_ready_ms = None
    first_future = None
    dispatched_text = None

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="kokoro-clause") as pool:
        def on_clause(clause_text):
            nonlocal first_future, dispatched_text
            if first_clause_enabled and voice is not None and first_future is None and clause_text.strip():
                dispatched_text = clause_text
                first_future = pool.submit(voice.synthesize, clause_text)

        gen = decoder_call(on_clause)
        pcm_parts = []
        if voice is not None and gen["text"].strip():
            pieces = gen["pieces"] or [gen["text"]]
            if first_future is not None and pieces and pieces[0] == dispatched_text:
                head_pcm = first_future.result()
                first_audio_ready_ms = (perf_counter() - t_start) * 1000.0
                if len(head_pcm):
                    pcm_parts.append(head_pcm)
                tail_pieces = pieces[1:]
            else:
                if first_future is not None:
                    first_future.result()
                tail_pieces = pieces
            for idx, piece in enumerate(tail_pieces):
                part = voice.synthesize(piece)
                if first_audio_ready_ms is None and len(part):
                    first_audio_ready_ms = (perf_counter() - t_start) * 1000.0
                if len(part):
                    pcm_parts.append(part)
        pcm = np.concatenate(pcm_parts).astype(np.float32) if pcm_parts else np.zeros(0, dtype=np.float32)

    clipping = int(np.sum(np.abs(pcm) > 1.0)) if len(pcm) else 0
    gen["first_audio_ready_ms"] = first_audio_ready_ms
    gen["total_turn_ms"] = (perf_counter() - t_start) * 1000.0
    gen["pcm_samples"] = int(len(pcm))
    gen["clipping_samples"] = clipping
    return gen, pcm


def record_push_to_talk():
    import sounddevice as sd

    chunks = []
    stop_evt = threading.Event()

    def callback(indata, frames, time_info, status):
        if not stop_evt.is_set():
            chunks.append(indata[:, 0].copy())

    input("Press Enter to start recording...")
    print("Recording... press Enter to stop.", flush=True)
    with sd.InputStream(samplerate=INPUT_RATE, channels=1, dtype="float32", blocksize=1280, callback=callback):
        input()
        stop_evt.set()
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    wave = np.concatenate(chunks).astype(np.float32)
    usable = (len(wave) // 1280) * 1280
    return np.ascontiguousarray(wave[:usable], dtype=np.float32)


def play_pcm(pcm):
    import sounddevice as sd

    if len(pcm) > 0:
        sd.play(pcm, samplerate=OUTPUT_RATE, blocking=True)


class P115LiveRunner:
    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        plan_path=DEFAULT_PLAN,
        voice_name="af_heart",
        use_tts=True,
        use_asr=True,
        use_gpu_lease=True,
    ):
        import torch

        from inkling_duplex.apple_reply_adapter import connected
        from inkling_duplex.timed_bridge import TimedBridge
        from scripts import v6_mapped_listener as mapped
        from scripts import v6_reply_data as reply_data

        torch.set_num_threads(1)
        self.plan = json.loads(Path(plan_path).read_bytes())
        self.stack = ExitStack()
        if use_gpu_lease:
            from scripts.local_gpu import acquire_gpu

            self.stack.enter_context(acquire_gpu("p115 live m5 demo"))

        self.render, _, stops = reply_data.tokenizer()
        from transformers import AutoTokenizer

        from scripts import v6_prosem_qwen_data as qd

        qd.vocabulary_pins()
        self.vocab = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
        self.stops = tuple(int(s) for s in stops)
        self.pad = int(self.plan["model"]["pad"])
        self.limit = int(self.plan["decoding"]["max_new_tokens"])

        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.bridge = TimedBridge.restore(state["bridge"]).eval().requires_grad_(False)
        self.listener = mapped.listener("late")
        from scripts import v6_reply as reply

        self.decoder = reply.load_decoder("mlx")
        self.stack.enter_context(
            connected(self.decoder.backbone, state["adapters"], self.plan["lora"], folded=True)
        )

        if use_asr or use_tts:
            from inkling_duplex.speech import KokoroOnnxVoice, WhisperWordRecognizer
        self.asr = WhisperWordRecognizer(model_name="base.en", align_ctc=False) if use_asr else None
        self.voice = None
        if use_tts:
            self.voice = KokoroOnnxVoice(
                voice=voice_name,
                model_path=DEFAULT_KOKORO_MODEL if DEFAULT_KOKORO_MODEL.is_file() else None,
                voices_path=DEFAULT_KOKORO_VOICES if DEFAULT_KOKORO_VOICES.is_file() else None,
            )
            self.voice.warm()

    def close(self):
        self.stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def build_prompt(self, user_text, history, slots, mode):
        import torch

        count = 0 if mode == "text" else int(slots.shape[1])
        ids = self.render(
            system_prompt=SYSTEM_PROMPT,
            history=history,
            user_text=user_text.strip(),
            num_audio_tokens=count,
        )
        prompt = torch.tensor([ids], dtype=torch.int64)
        features = (
            {"bridge": None, "slots": None, "zero": False}
            if mode == "text"
            else {"bridge": self.bridge, "slots": slots, "zero": False}
        )
        return prompt, features

    def run_turn(self, wave, user_text=None, history=None, mode="audio", first_clause=True, synthesize=True):
        history = list(history or [])
        t_asr0 = perf_counter()
        if user_text is None:
            if self.asr is None:
                raise ValueError("Provide user_text when ASR is disabled")
            user_text = self.asr.transcribe(wave).strip()
        asr_ms = (perf_counter() - t_asr0) * 1000.0

        t_lis0 = perf_counter()
        slots = None if mode == "text" else pack_late16_slots(self.listener, wave, mode=mode)
        listener_ms = (perf_counter() - t_lis0) * 1000.0

        prompt, features = self.build_prompt(user_text, history, slots, mode)
        active_voice = self.voice if synthesize else None

        gen, pcm = synthesize_streaming(
            active_voice,
            lambda on_clause: stream_generate_with_clause(
                self.decoder, prompt, self.pad, self.stops, self.limit, self.vocab, features, on_first_clause=on_clause
            ),
            first_clause_enabled=first_clause,
        )
        gen["mode"] = mode
        gen["transcript"] = user_text
        gen["asr_ms"] = round(asr_ms, 2)
        gen["listener_ms"] = round(listener_ms, 2)
        gen["audio_tokens"] = 0 if slots is None else int(slots.shape[1])
        gen["end_to_first_audio_ms"] = (
            round(asr_ms + listener_ms + gen["first_audio_ready_ms"], 2)
            if gen["first_audio_ready_ms"] is not None
            else None
        )
        return gen, pcm


def run_verify(runner, out_path):
    from scripts import v6_reply_lora_late16_cmd_v2 as p115

    panel = p115.load_public_panels()["test"]
    job_dir = Path("out/encoder_v6/reply_lora_late16_cmd_v2/jobs/2a9fc323b3e1414fb945749f7b55cd05")
    with np.load(job_dir / "late16.npz", allow_pickle=False) as raw:
        gpu_gen = raw["generated"]
        gpu_len = raw["lengths"]
    gpu_texts, _ = p115.worker.decode_sequences(
        lambda ids: runner.vocab.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
        gpu_gen,
        gpu_len,
        runner.stops,
    )

    parity_rows = []
    for idx in range(min(5, len(panel["clips"]))):
        clip = panel["clips"][idx]
        wave = load_wave_16k(Path(clip["audio_path"]))
        res, _ = runner.run_turn(
            wave,
            user_text=clip["script_text"],
            history=clip["history"],
            mode="audio",
            first_clause=True,
            synthesize=False,
        )
        parity_rows.append(
            {
                "clip_index": idx,
                "audio_path": clip["audio_path"],
                "delivery": clip["delivery"],
                "mlx_text": res["text"],
                "gpu_text": gpu_texts[idx],
                "exact_text_match": res["text"] == gpu_texts[idx],
                "first_token_ms": round(res["first_token_ms"], 2),
                "total_decode_ms": round(res["total_decode_ms"], 2),
            }
        )

    bench_clip = panel["clips"][0]
    bench_wave = load_wave_16k(Path(bench_clip["audio_path"]))
    runner.run_turn(bench_wave, user_text=bench_clip["script_text"], history=bench_clip["history"], mode="audio", first_clause=True, synthesize=True)

    paired = []
    for rep in range(4):
        clause_res, clause_pcm = runner.run_turn(
            bench_wave,
            user_text=bench_clip["script_text"],
            history=bench_clip["history"],
            mode="audio",
            first_clause=True,
            synthesize=True,
        )
        full_res, full_pcm = runner.run_turn(
            bench_wave,
            user_text=bench_clip["script_text"],
            history=bench_clip["history"],
            mode="audio",
            first_clause=False,
            synthesize=True,
        )
        paired.append(
            {
                "run": rep,
                "clause_text": clause_res["text"],
                "full_text": full_res["text"],
                "text_equal": clause_res["text"] == full_res["text"],
                "clause_first_audio_ms": round(clause_res["first_audio_ready_ms"], 2),
                "full_first_audio_ms": round(full_res["first_audio_ready_ms"], 2),
                "clause_end_to_first_audio_ms": clause_res["end_to_first_audio_ms"],
                "full_end_to_first_audio_ms": full_res["end_to_first_audio_ms"],
                "listener_ms": clause_res["listener_ms"],
                "clipping": clause_res["clipping_samples"],
                "full_clipping": full_res["clipping_samples"],
                "pcm_samples": clause_res["pcm_samples"],
            }
        )

    clause_e2a = [r["clause_end_to_first_audio_ms"] for r in paired]
    full_e2a = [r["full_end_to_first_audio_ms"] for r in paired]
    clause_reply_fa = [r["clause_first_audio_ms"] for r in paired]
    full_reply_fa = [r["full_first_audio_ms"] for r in paired]
    summary = {
        "parity_exact_matches": sum(r["exact_text_match"] for r in parity_rows),
        "parity_total": len(parity_rows),
        "parity_rows": parity_rows,
        "latency_pairs": paired,
        "clause_first_audio_median_ms": round(float(np.median(clause_reply_fa)), 2),
        "full_first_audio_median_ms": round(float(np.median(full_reply_fa)), 2),
        "paired_reply_speedup_median_ms": round(float(np.median([f - c for f, c in zip(full_reply_fa, clause_reply_fa)])), 2),
        "clause_end_to_first_audio_median_ms": round(float(np.median(clause_e2a)), 2),
        "full_end_to_first_audio_median_ms": round(float(np.median(full_e2a)), 2),
        "zero_clipping": all(r["clipping"] == 0 and r["full_clipping"] == 0 for r in paired),
        "all_text_equal": all(r["text_equal"] for r in paired),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="End-to-end Apple M5 live interactive runner for P115 late16 LoRA")
    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--mic", action="store_true")
    mode_grp.add_argument("--file", type=Path)
    mode_grp.add_argument("--verify", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--mode", choices=("audio", "timing", "text"), default="audio")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--text", default=None)
    parser.add_argument("--context", default=None)
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--no-play", action="store_true")
    parser.add_argument("--save-wav", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    with P115LiveRunner(
        checkpoint_path=args.checkpoint,
        plan_path=args.plan,
        voice_name=args.voice,
        use_tts=not args.no_tts,
        use_asr=not args.verify and args.text is None,
    ) as runner:
        if args.verify:
            run_verify(runner, args.json_out)
            return

        if args.file:
            wave = load_wave_16k(args.file)
            history = [{"role": "assistant", "text": args.context}] if args.context else []
            modes = ("audio", "timing", "text") if args.compare else (args.mode,)
            results = {}
            chosen_pcm = None
            for m in modes:
                res, pcm = runner.run_turn(
                    wave,
                    user_text=args.text,
                    history=history,
                    mode=m,
                    first_clause=True,
                    synthesize=(not args.no_tts and m == modes[0]),
                )
                results[m] = res
                if m == modes[0]:
                    chosen_pcm = pcm
                print(
                    f"[{m}] transcript={res['transcript']!r} | reply={res['text']!r} "
                    f"| listener={res['listener_ms']}ms decode={res['total_decode_ms']:.0f}ms "
                    f"first_audio={res['end_to_first_audio_ms']}ms",
                    flush=True,
                )
            if args.save_wav and chosen_pcm is not None and len(chosen_pcm):
                args.save_wav.parent.mkdir(parents=True, exist_ok=True)
                sf.write(args.save_wav, chosen_pcm, OUTPUT_RATE)
            if chosen_pcm is not None and not args.no_play and not args.no_tts:
                play_pcm(chosen_pcm)
            if args.json_out:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
            return

        history = []
        active_mode = args.mode
        compare = args.compare
        print("P115 Live M5 Demo ready. Commands: /compare, /mode audio|timing|text, /reset, /quit", flush=True)
        while True:
            cmd = input(f"\n[{active_mode}{' +compare' if compare else ''}] Enter to speak (or /cmd): ").strip()
            if cmd == "/quit":
                break
            if cmd == "/reset":
                history.clear()
                print("History cleared.", flush=True)
                continue
            if cmd == "/compare":
                compare = not compare
                print(f"Compare mode: {compare}", flush=True)
                continue
            if cmd.startswith("/mode "):
                cand = cmd.split(maxsplit=1)[1].strip()
                if cand in ("audio", "timing", "text"):
                    active_mode = cand
                    print(f"Mode set to: {active_mode}", flush=True)
                continue
            wave = record_push_to_talk()
            if len(wave) < 1280:
                print("Too short—try again.", flush=True)
                continue
            modes = ("audio", "timing", "text") if compare else (active_mode,)
            first_res = None
            first_pcm = None
            transcript = None
            for m in modes:
                res, pcm = runner.run_turn(
                    wave,
                    user_text=transcript,
                    history=history[-4:],
                    mode=m,
                    first_clause=True,
                    synthesize=(not args.no_tts and m == modes[0]),
                )
                transcript = res["transcript"]
                if first_res is None:
                    first_res = res
                    first_pcm = pcm
                print(
                    f"  [{m:6s}] {res['text']}  "
                    f"(asr {res['asr_ms']:.0f}ms | lis {res['listener_ms']:.0f}ms | 1st_audio {res['end_to_first_audio_ms']}ms)",
                    flush=True,
                )
            if first_pcm is not None and not args.no_play and not args.no_tts:
                play_pcm(first_pcm)
            if first_res and first_res["transcript"] and first_res["text"]:
                history.append({"role": "user", "text": first_res["transcript"]})
                history.append({"role": "assistant", "text": first_res["text"]})


if __name__ == "__main__":
    main()

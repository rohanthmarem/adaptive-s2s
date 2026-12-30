from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts import reasoning_prefix_reply_lock as auth


ROOT = Path(__file__).resolve().parents[1]
require = auth.require
p97 = auth.p97
CONTRACT = {
    "study": "P103", "promotion": False, "scope": "isolated_file_no_playback",
    "mode": "complete", "voice": "af_heart", "speed": 1.0, "mlx_tf32": False,
    "delivery_origin": "after_recognition", "first_pcm": "complete_synthesis_return",
    "input_rate": 16000,
}


def options(argv=None):
    cli = argparse.ArgumentParser(description="P103 isolated M5 research reply", allow_abbrev=False)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--bind", metavar="P97_RESULT_SHA256")
    group.add_argument("--file", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--control", choices=("audio", "text"))
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--compare", type=Path, metavar="PRIOR_DIRECTORY")
    args = cli.parse_args(argv)
    if args.bind is not None:
        if args.out or args.control or args.audit or args.compare:
            cli.error("Issue authorization separately from speech")
    elif not args.out or not args.control:
        cli.error("File mode requires --out and an explicit --control")
    args.asr, args.mode = "stream", "complete"
    return args


@contextmanager
def session(worker, args, binding):
    from inkling_duplex import reasoning_softprefix as speech
    from inkling_duplex import tone_attention_apple as apple
    from inkling_duplex.prefix_reply import JointInput, PrefixReplies
    from inkling_duplex.prefix_reply_apple import PrefixDecoder
    from scripts import reasoning_softprefix_data as data
    from scripts import v6_attention_reply as app
    from scripts import v6_reply as reply
    from scripts import v6_reply_stream as stream
    from scripts import v6_turn_reply as qwen

    model = p97.plan()["model"]
    refs = p97.references()
    original = refs["reply_plan"]["sources"]
    system = p97.literal(original["scenario_revision"], original["scenario_default"], "DEFAULT_SYSTEM_PROMPT")
    require(
        qwen.qd.CFG["model"] == model["repo"] and qwen.qd.CFG["revision"] == model["revision"]
        and model["files"] == qwen.WEIGHTS | {"config.json": refs["reply_inputs"]["tokenizer"]["config.json"]}
        and model["audio"] == [speech.START, speech.AUDIO, speech.END]
        and model["pad"] == speech.PAD and model["stops"] == [speech.STOP, speech.PAD]
        and model["body"] == app.parity.MODEL and speech.PLAN_SHA == binding["plan"],
        "Different Qwen snapshot, tokenizer or protocol",
    )
    with stream.lease("mlx"):
        record, assets = app.speech_assets(args)
        require(assets["runtime"] == binding["files"]["experiments/encoder_v6/spoken_runtime.json"]
                and assets["asr"] == binding["files"]["experiments/decode/live_asr/assets.json"],
                "Unbound speech assets")
        listener = prefix = None
        if args.control == "audio":
            from scripts import reasoning_softprefix_prepare as prepare

            expected = refs["wf_stream_test"]["inputs"]
            extra, _ = prepare.registration()
            prepare.verify_listener(expected, extra)
            prefix = speech.load_prefix(auth.WEIGHT, binding["g960"])
            gated = prepare.timing.replay
            listener = gated.build("gated", gated.reader("gated"))
            prepare.verify_listener(expected, extra)
        vocab = data.load_tokens()
        apple.require_precision()
        mx, _ = apple._runtime()
        source = JointInput(listener)
        engine = PrefixDecoder(reply.load_decoder("mlx"), prefix)
        agent = PrefixReplies(worker, source, engine, vocab, system, control=args.control, audit=args.audit)
        try:
            yield agent, source, record, {
                "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
                "tokenizer": refs["reply_inputs"]["tokenizer"], "model": model["files"],
                "speech": assets,
            }
        finally:
            agent.invalidate()
            agent.generator = None
            del engine
            mx.synchronize()
            mx.clear_cache()


@contextmanager
def serving(args, binding):
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="p103") as worker:
        stack = ExitStack()
        try:
            yield worker.submit(stack.enter_context, session(worker, args, binding)).result()
        finally:
            worker.submit(stack.close).result()


def validate(info, folder):
    from scripts.v6_attention_reply import audio_record

    row, timing = info["request"], info["timing"]
    audio = info["control"] == "audio"
    require(
        all(info[key] == value for key, value in CONTRACT.items()) and info["promotion"] is False
        and info["latency_eligible"] is (not info["audit"]) and type(info["scientific_gate"]) is bool
        and info["control"] in ("audio", "text") and row["control"] == info["control"]
        and row["status"] == "candidate" and row["phrases"] == 1
        and 1 < row["generated_count"] <= 40 and row["stop_id"] in (248046, 248044)
        and 1 <= row["prompt_tokens"] <= 224 and row["tick_source"] == ("stream" if audio else "none"),
        "No complete approved speech",
    )
    proof = ("input_pcm_sha256", "asr_sha256", "prompt_sha256", "token_sha256", "approved_sha256",
             "input_samples", "prompt_tokens", "audio_tokens", "generated_count", "stop_id", "status")
    acoustic = ("slots_sha256", "projection_sha256", "injection_sha256", "ticks", "ignored_tail_samples")
    if audio:
        ticks, tail = divmod(row["input_samples"], 1280)
        require(ticks and row["ticks"] == ticks and row["ignored_tail_samples"] == tail
                and row["audio_tokens"] == (ticks + 3) // 4 + 1, "Wrong speech clock")
        proof += acoustic
    else:
        require(row["audio_tokens"] == 0 and set(acoustic).isdisjoint(row), "Non-blind text arm")
    if info["audit"]:
        require(row["cache_steps"] == row["generated_count"] and row["cache_tokens_equal"] is True
                and row["decoder_reset_equal"] is True
                and (not audio or (row["text_reset_equal"] is row["listener_reset_equal"] is True
                                   and row["projector_fp32_max_abs"] <= 5e-5)),
                "Incomplete numerical audit")
    capture, delivery = timing["timing"], timing["delivery"]
    durations = [info["startup_s"], info["isolated_s"], capture["push_s"], capture["finish_s"],
                 delivery["synthesis_s"], delivery["first_nonzero_pcm_s"],
                 *(row[k] for k in ("listener_push_s", "listener_finish_s", "asr_push_s", "asr_finish_s",
                                    "projection_s", "prefill_s", "generation_s", "approval_s"))]
    require(all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in durations)
            and capture["blocks"] == (row["input_samples"] + 1279) // 1280
            and 0 < row["prefill_s"] <= row["generation_s"] <= row["decoder_total_s"]
            and 0 < row["decoder_first_s"] <= row["first_token_s"] <= row["first_phrase_s"] <= row["elapsed_s"]
            and 0 < delivery["first_nonzero_pcm_s"] <= delivery["wall_s"] <= info["isolated_s"],
            "Inconsistent timing")
    wav = folder / "reply.wav"
    require(wav.is_file() and not wav.is_symlink(), "Missing approved waveform")
    result = audio_record(wav, timing, row)
    require(result is not None, "Speech delivery was incomplete")
    return {"binding": info["binding"], "control": info["control"], "pins": info["pins"],
            "g960": info["g960"], "scientific_gate": info["scientific_gate"],
            "request": {k: row[k] for k in proof}, "audio": result}


def compare(path, proof):
    report = path / "model.json"
    require(not report.is_symlink() and 0 < report.stat().st_size <= 1_000_000, "Invalid replay receipt")
    prior = json.loads(report.read_bytes())
    require(prior["pid"] != os.getpid() and prior["error"] is None
            and prior["audio"] == proof["audio"]
            and p97.encoded(validate(prior, path)) == p97.encoded(proof),
            "Fresh replay differs from the original speech chain")
    return {"exact": True, "prior_sha256": p97.digest(report)}


def run(args, sha, binding, start):
    from scripts import v6_attention_reply as app
    from scripts import v6_call as calls

    app.fresh_process()
    args.file = args.file.expanduser().resolve(strict=True)
    args.out = args.out.expanduser().resolve()
    for sealed in (p97.ROOT, app.parity.job.WORK / "runs", p97.RECORDS):
        require(not args.out.is_relative_to(sealed.resolve()), "Choose a new, unsealed output directory")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    info = {
        **CONTRACT, "control": args.control, "audit": args.audit, "pid": os.getpid(),
        "binding": sha, "g960": binding["g960"], "scientific_gate": binding["scientific_gate"],
        "latency_eligible": not args.audit, "audio": None, "error": None,
    }
    with TemporaryDirectory(dir=args.out) as temp:
        folder = Path(temp)
        try:
            with serving(args, binding) as (agent, source, record, pins), calls.speech_environment():
                info.update(startup_s=perf_counter() - start, pins=pins)
                began = perf_counter()
                try:
                    timing, produced = app.tone.isolated(args, record, agent, source, folder)
                finally:
                    info["isolated_s"] = perf_counter() - began
                    if agent.measurements:
                        (info["request"],) = agent.measurements
                info["timing"] = timing
            require(produced, "No speech approved")
            proof = validate(info, folder)
            if args.compare:
                info["replay"] = compare(args.compare.expanduser().resolve(strict=True), proof)
            require(auth.authorized() == (sha, binding), "Authorization changed during speech")
            os.link(folder / "reply.wav", args.out / "reply.wav")
            info["audio"] = proof["audio"]
        except BaseException as exc:
            info["error"] = type(exc).__name__
            raise
        finally:
            info["wall_s"] = perf_counter() - start
            info["peak_rss_bytes"] = p97.peak()
            app.tone.save(args.out / "model.json", info)
    return info


def main(argv=None):
    start = perf_counter()
    args = options(argv)
    os.chdir(ROOT)
    p97.one_thread()
    sys.path[:0] = [str(ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    if args.bind is not None:
        print("authorization", auth.bind(args.bind), flush=True)
        return
    sha, binding = auth.authorized()
    from guard_spoken_reasoning import environment, preflight

    preflight()
    os.environ.update(environment())
    import torch

    torch.set_num_threads(1)
    result = run(args, sha, binding, start)
    print(json.dumps({"audio": result["audio"], "wall_s": result["wall_s"]}))


if __name__ == "__main__":
    main()

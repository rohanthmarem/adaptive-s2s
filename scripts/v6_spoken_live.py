import argparse
import gc
import os
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from scripts import v6_spoken_ledger as ledger
from scripts import v6_spoken_panel as panel
from scripts.v6_spoken_panel import PLAN, freeze, source

OPTIONS = PLAN["settings"]
SYNTHESIS = Path("out/synthesis/accelerate")


def replay_args(runtime, mode):
    settings = runtime["settings"]
    return SimpleNamespace(
        encoder=Path(runtime["encoding"]),
        event_head=Path(settings["event_head"]),
        word_focus=Path(settings["word_focus"]),
        word_timing=Path(settings["word_timing"]),
        streaming_asr=mode,
        endpoint=OPTIONS["endpoint"],
        join_unspoken=OPTIONS["join_unspoken"],
        check_head=None,
    )


def profiles(runtime):
    from scripts.v6_live import Settings, options_for

    return {
        label: asdict(
            Settings(
                **options_for(replay_args(runtime, mode), name),
                speculate=OPTIONS["speculate"],
            )
        )
        for label, (name, mode) in PLAN["arms"].items()
    }


def playback(player, calls):
    played = [
        (text, samples) for text, total, samples in player.played if total == samples
    ]
    complete = (
        bool(played)
        and not player.active
        and played == [(r["text"], r["samples"]) for r in calls]
    )
    return {"played": [t for t, _ in played], "audio_complete": complete}


def manifest():
    from scripts import decode_live_asr_assets as assets
    from scripts import policy_spoken_capture as capture

    runtime = source.read(source.PROTOCOL)["runtime"]
    capture.verify_assets(runtime)
    assets.verify()
    code = [
        panel.DESIGN,
        panel.PANEL,
        assets.PINS,
        *sorted(Path("scripts").glob("v6_spoken*.py")),
        *sorted(Path("scripts/decode_live_asr_gamma").glob("*.py")),
        *(
            Path("scripts") / name
            for name in (
                "decode_live_asr_assets.py",
                "decode_live_asr_models.py",
                "v6_note_alignment.py",
                "v6_live.py",
            )
        ),
        *(
            Path("src/inkling_duplex") / name
            for name in ("live.py", "streaming_asr.py")
        ),
        *(Path("src/adaptive_s2s") / name for name in ("tts.py", "tick_alignment.py")),
    ]
    decoder = runtime["decoder"] | {"cache_prompt": True}
    if (
        decoder["max_tokens"] != OPTIONS["max_tokens"]
        or decoder["temperature"] != OPTIONS["temperature"]
        or runtime["append_prefill"] != OPTIONS["append_prefill"]
    ):
        raise ValueError("Changed decoder generation settings")
    synthesis = panel.verify_files(
        SYNTHESIS / name for name in ("kokoro.onnx", "synthesis.dylib", "manifest.json")
    )
    synthesis["voices"] = source.file_hash(
        Path.home() / ".cache/adaptive-s2s/kokoro/voices-v1.0.bin"
    )
    return {
        "files": capture.frozen_sources() | panel.verify_files(code),
        "model": runtime["model_id"],
        "assets": runtime["assets"],
        "decoder": decoder,
        "synthesis": synthesis,
        "profiles": profiles(runtime),
    }


def production(man):
    import httpx
    import numpy as np
    import torch
    from policy_spoken_run import URL, validate_launcher, validate_server

    from scripts import v6_live as live

    if (
        os.environ.get("HF_HUB_OFFLINE") != "1"
        or Path(os.environ.get("INKLING_KOKORO_CPU", "")).resolve()
        != SYNTHESIS.resolve()
        or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider"
    ):
        raise ValueError("Expected offline CPU speech setup")
    torch.set_num_threads(1)
    decoder = man["decoder"]
    validate_launcher(decoder)
    client = live.Inkling(
        URL,
        append_prefill=OPTIONS["append_prefill"],
        **{k: decoder[k] for k in ("slot", "max_tokens", "temperature", "lora")},
    )
    client.client.close()
    client.client = httpx.Client(timeout=60, trust_env=False)
    try:
        validate_server(client.client, decoder)
        voice = live.KokoroOnnxVoice(voice=OPTIONS["voice"], speed=OPTIONS["speed"])
        recognizer = live.WhisperWordRecognizer(model_name="base.en", align_ctc=False)
        recognizer.words(np.zeros(OPTIONS["warm_silence_samples"], np.float32))
        voice.warm()
        runtime = source.read(source.PROTOCOL)["runtime"]
        config = live.streaming_options(replay_args(runtime, "gamma_text"))
        return SimpleNamespace(
            url=URL, client=client, recognizer=recognizer, voice=voice, config=config
        )
    except BaseException:
        client.client.close()
        raise


def trial(components, profile, path, files, mode):
    from scripts import v6_live as live

    class Recording(live.FileSource):
        def start(self, player, recorder):
            self.player = player
            super().start(player, recorder)

    class Gate(live.SileroStream):
        def __init__(self):
            super().__init__()
            self.probabilities = []

        def feed(self, frame):
            p = super().feed(frame)
            self.probabilities.append(float(p))
            return p

    before = time.process_time()
    settings = live.Settings(**profile)
    if asdict(settings) != profile:
        raise ValueError("Nonreproducible settings")
    timed = live.TimedInkling(components.client)
    styled = live.StyledVoice(components.voice)
    vad = Gate()
    analyzer = live.CausalProsodyAnalyzer.from_checkpoint(
        affect_path=settings.affect_encoder
    )
    binding = live.LiveComponents(
        components.recognizer,
        vad,
        live.StaticTurnEnd(),
        styled,
        timed,
        prosody=analyzer,
    )
    recording = Recording(path, tail_s=OPTIONS["tail_s"])
    arguments = live.streaming_arguments(components.config if mode else None)
    start = time.perf_counter()
    ready = time.process_time()
    summary = live.converse(
        recording, settings, components.url, files.log, binding, **arguments
    )
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - ready
    measure = live.measure(summary, files.log, timed, styled)
    return playback(recording.player, styled.calls) | {
        "wall_seconds": elapsed,
        "cpu_seconds": cpu,
        "setup_cpu_seconds": ready - before,
        "vad": vad.probabilities,
        "measure": measure,
        "streams": timed.streams,
        "calls": styled.calls,
    }


def run(args, tasks, man):
    from policy_spoken_run import validate_server

    from scripts import v6_live as live

    smoke = args.action == "smoke"
    if smoke:
        path = Path(live.verify_ranking_clips()[0]["path"])
        tasks = ledger.jobs(
            [
                {
                    "key": "smoke",
                    "arms": list(PLAN["arms"]),
                    "sha256": source.file_hash(path),
                }
            ]
        )
        root = panel.BASE / "smoke" / str(time.time_ns())
        lock = "unscored"
    else:
        if source.read(ledger.LOCK) != man:
            raise ValueError("Unfrozen model setup")
        root = ledger.OUTPUT
        lock = source.file_hash(ledger.LOCK)
    start = ledger.cursor(root, tasks, lock, preserve=args.resume)
    if start == len(tasks):
        return
    stop = time.monotonic() + args.seconds
    components = production(man)
    print("start", start, "total", len(tasks), flush=True)
    try:
        for task in tasks[start:]:
            if time.monotonic() >= stop:
                break
            if not smoke:
                path = panel.path_for(task["key"])
            if source.file_hash(path) != task["audio"]:
                raise ValueError("Changed recording")
            validate_server(components.client.client, man["decoder"])
            profile = man["profiles"][task["arm"]]
            mode = PLAN["arms"][task["arm"]][1]
            files = ledger.Files(root, task)
            files.start(lock)
            try:
                result = trial(components, profile, path, files, mode)
                files.finish(lock, result)
            except Exception as exc:
                if not files.record.exists():
                    files.fail(lock, type(exc).__name__)
                raise
            print(
                "trial",
                task["ordinal"],
                task["arm"],
                round(result["wall_seconds"], 2),
                round(result["cpu_seconds"], 2),
                flush=True,
            )
            if smoke:
                print(
                    "smoke",
                    result["audio_complete"],
                    result["measure"]["valid"],
                    source.read(files.log)["latency"].get("streaming_asr"),
                    flush=True,
                )
            gc.collect()
    finally:
        components.client.client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "freeze", "run", "seal", "verify"))
    parser.add_argument("--seconds", type=float, default=float("inf"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cohort = panel.verify()
    tasks = ledger.jobs(cohort["recordings"])
    if args.action in ("seal", "verify"):
        lock = source.file_hash(ledger.LOCK)
        seal = ledger.seal(ledger.OUTPUT, tasks, lock)
        if args.action == "seal":
            freeze(ledger.SEALED, seal)
        if seal != source.read(ledger.SEALED):
            raise ValueError("Changed trials")
        print(len(tasks), source.file_hash(ledger.SEALED))
        return
    man = manifest()
    if args.action == "freeze":
        freeze(ledger.LOCK, man)
        print(source.file_hash(ledger.LOCK))
    else:
        run(args, tasks, man)


if __name__ == "__main__":
    main()

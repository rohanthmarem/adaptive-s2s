import json
from contextlib import contextmanager
from pathlib import Path


PLAN = Path("experiments/decode/d42/plan.json")
SMOKE = "ce24399378cd78825fcb6189a9d666d05c3a10799bae3337a3052c3a1ad4d060"
CACHE_BYTES = 64 * 1024**2
PARITY = "e912680d8203563a2085f72e3f26fff802af5de2"


def check_input(path, expected):
    import soundfile as sf

    from scripts.v6_attention_reply import pcm_sha256

    if not path.is_file() or path.stat().st_size > 2**21:
        raise ValueError("Expected a bounded AMI WAV file")
    with sf.SoundFile(path) as wav:
        if (
            (wav.format, wav.subtype, wav.samplerate, wav.channels) != ("WAV", "FLOAT", 16000, 1)
            or not 1280 <= len(wav) <= 480000
            or pcm_sha256(wav.read(dtype="float32")) != expected
        ):
            raise ValueError("Expected the pinned D27 AMI smoke recording")


def reference():
    from scripts import v6_attention_reply as app
    from scripts.reasoning_audio_repair import apple_runtime, slim_pilot, slim_stage
    from scripts.reasoning_audio_repair.common import CONFIG, ROOT, require

    raw = app.parity._committed(PLAN)
    plan = json.loads(raw)
    require(plan["study"] == "D42" and plan["input_pcm_sha256"] == SMOKE
            and plan["cache_limit_bytes"] == CACHE_BYTES and plan["slim_parity_blob"] == PARITY,
            "d42_plan")
    for name, digest in plan["sources"].items():
        require(app.committed(name) == digest, "d42_source")
    saved = slim_stage.pinned(CONFIG.with_name("slim_format_parity_result.json"), PARITY)
    design = slim_stage.pinned(CONFIG.with_name("slim_runtime.json"), saved["design"])
    revision = slim_stage.pinned(CONFIG.with_name("slim_format.json"), saved["format_fix"])
    require(revision["design"] == saved["design"] and saved["guard"]["ok"]
            and saved["authenticated_against"]["matched"], "d42_reference")
    files = slim_stage.format_sources(design["files"], revision["files"])
    names = ("common", "guard", "apple_runtime", "weight_header", "recognition", "slim_stage", "slim_weights")
    dependencies = [f"scripts/reasoning_audio_repair/{name}.py" for name in names]
    dependencies += ["src/inkling_duplex/apple_generation.py", str(CONFIG.relative_to(ROOT))]
    apple_runtime.source_pins(ROOT, {path: files[path] for path in dependencies})
    header = CONFIG.with_name("weight_inventory.json")
    inventory = slim_stage.pinned(header, files[str(header.relative_to(ROOT))])["results"][-1]
    require(inventory["stage"] == "weight" and inventory["ok"], "d42_inventory")
    report = saved["guard"]["report"]
    require(report["reference_pin"] == plan["reference_pin"]
            and report["checkpoint"] == plan["checkpoint_sha256"], "d42_checkpoint")
    check = slim_pilot.Reference(inventory["report"], report)
    check.compare(report)
    return check, design["runtime"], {
        "study": "D42", "plan_sha256": app.parity._sha(raw), "slim_parity_blob": PARITY,
        "input_pcm_sha256": SMOKE, "cache_limit_bytes": CACHE_BYTES,
    }


def check_snapshot(qwen, spec, folder):
    weights = {k: v for k, v in qwen.WEIGHTS.items() if k.endswith(".safetensors")}
    if (
        spec["weights"] != weights
        or spec["revision"] != qwen.qd.CFG["revision"]
        or spec["repository"] != qwen.qd.CFG["model"]
        or spec["tokenizer"] != qwen.qd.vocabulary_pins()
        or qwen.snapshot() != folder
    ):
        raise ValueError("D42 requires the identical P40 Qwen snapshot")


def memory(mx):
    return {
        "active_bytes": mx.get_active_memory(),
        "cache_bytes": mx.get_cache_memory(),
        "peak_active_bytes": mx.get_peak_memory(),
    }


@contextmanager
def capped(mx, proof):
    if not mx.metal.is_available() or mx.default_device().type != mx.gpu:
        raise RuntimeError("D42 requires Metal")
    previous = mx.set_cache_limit(CACHE_BYTES)
    try:
        proof["prior_limit_bytes"] = previous
        proof["before_load"] = memory(mx)
        yield
    finally:
        try:
            mx.synchronize()
            proof["after_release"] = memory(mx)
            mx.clear_cache()
            proof["after_clear"] = memory(mx)
        finally:
            if mx.set_cache_limit(previous) != CACHE_BYTES:
                raise RuntimeError("D42 cache limit changed during serving")
            proof["limit_restored"] = True


def load_checked(mx, check, verify, proof):
    decoder, report = verify(check.inventory, check.report["reference_pin"])
    mx.synchronize()
    proof["loaded"] = memory(mx)
    report["metal_peak_bytes"] = proof["loaded"]["peak_active_bytes"]
    check.compare(report)
    proof["comparison"] = report
    mx.clear_cache()
    proof["before_serving"] = memory(mx)
    return decoder


@contextmanager
def decoder_context(backend):
    if backend != "mlx":
        raise ValueError("D42 requires the P40 MLX backend")
    from inkling_duplex import tone_attention_apple as apple
    from scripts import v6_turn_reply as qwen
    from scripts.reasoning_audio_repair import apple_runtime, recognition, slim_weights

    apple.require_precision()
    import mlx.core as mx
    from inkling_duplex.apple_generation import AppleDecoder

    check, runtime, proof = reference()
    spec = slim_weights.PLAN["decoder"]
    check_snapshot(qwen, spec, recognition.snapshot(spec))
    with apple_runtime.bound(runtime), capped(mx, proof):
        decoder = load_checked(mx, check, slim_weights.verify, proof)
        try:
            if type(decoder) is not AppleDecoder:
                raise TypeError("Expected the frozen P40 decoder")
            yield decoder, proof
        finally:
            del decoder


def main(argv=None):
    from scripts import v6_attention_reply as app

    args = app.options(argv)
    if args.control != "audio":
        raise ValueError("D42 requires audio conditioning")
    if args.mode != "complete":
        raise ValueError("D42 requires --mode complete")
    app.fresh_process()
    check_input(args.file.expanduser().resolve(strict=True), SMOKE)
    app.main(argv, decoder_context=decoder_context)


if __name__ == "__main__":
    main()

from __future__ import annotations

import hashlib
import io
import json
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from inkling_duplex.sentence_preview import CAP, GAP, STOPS, OnsetKokoro
from scripts.v6_sentence_preview import ROWS, _report, check_guard, collect
from scripts.v6_tone_generate import _tokens


P40 = "7dc00d782882620853199f15d19320d6fee810882e92213f37481d64f63d6011"
BACKBONE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
DEV = "3dde47cd3d472bf4474bdbd597f25dc10688d6b10cf968259c96b8a8caeda372"
CONTEXT = "0b9f682659ada1269e2b67e5ff0124a9d9b6165f3d6244bb17d284bb91154349"
TOKENIZER = {
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
}
VOICE = "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"
ONNX = "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5"
ACCELERATE = {
    "kokoro.onnx": "b9e5078fa7bd7ee6ad5bed9931d28f9442b4c8effc4535c116516e318d24896c",
    "manifest.json": "b986093b0d8721e6b322d08755dc4af403b6fa488c07d58d97e2daaaacfe9115",
    "synthesis.dylib": "371e08dba595c57683e79f95844c0c514fd429e7416dc18bf0664ee59970ce3f",
}


def _verify(path, digest):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected {Path(path).name} digest")


def _prompts(raw):
    if type(raw) is not bytes or hashlib.sha256(raw).hexdigest() != DEV:
        raise ValueError("Expected the original P40 development input")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if sorted(archive.files) != ["prompts", "targets"]:
            raise ValueError("Unexpected P40 fields")
        prompts = archive["prompts"]
    if prompts.shape != (73, 224) or prompts.dtype != np.int64:
        raise ValueError("Changed P40 prompt panel")
    result = {}
    for index in ROWS:
        row = prompts[index]
        n = int((row >= 0).sum())
        if np.any(row[n:] != -1):
            raise ValueError("Unexpected prompt padding")
        result[index] = _tokens(row[:n], 248320, prompt=True)
    if len(set(map(tuple, result.values()))) != len(ROWS):
        raise ValueError("Duplicate P40 prompts")
    return result


class _CPUVoice(OnsetKokoro):
    def _create_model(self):
        model = super()._create_model()
        if (
            model.sess.get_providers() != ["CPUExecutionProvider"]
            or model.sess.get_session_options().intra_op_num_threads != 1
        ):
            raise RuntimeError("Expected dedicated one-thread CPU Kokoro")
        return model


def _native(generator, vocab, voice, prompts, guard, emit, setup, device):
    import onnxruntime

    packages = {"onnxruntime": onnxruntime.__version__, "kokoro-onnx": version("kokoro-onnx"), "numpy": np.__version__}
    start = perf_counter_ns()
    result = collect(generator, vocab, voice, prompts, guard=guard, emit=emit)
    elapsed = perf_counter_ns() - start
    return {
        "study": "D39", "device": device, "scope": "P40_exposed_development_context",
        "p40": P40, "checkpoint": CONTEXT, "backbone": BACKBONE, "inputs": DEV,
        "voice": VOICE, "kokoro": ACCELERATE if voice.cpu_bundle else ONNX,
        "packages": packages,
        "sample_rate": 24000, "gap": GAP, "cap": CAP, "stops": list(STOPS),
        "setup_ns": start - setup, "warm_ns": result["warm_ns"], "panel_ns": elapsed,
        "timing_evidence": True, "origin": "fresh_stream_start", "rows": result["rows"],
        "summary": _report(result["rows"]),
    }


def run_m5(*, guard, emit):
    check_guard(guard)
    setup = perf_counter_ns()
    from scripts import v6_reply_stream as runtime
    from scripts import v6_tone_attention_parity as prior

    auth = prior._authority()
    config = json.loads(prior._committed(prior.job.PLAN))
    if (
        auth.predictions != P40 or auth.outputs["context.pt"] != CONTEXT
        or auth.header["files"]["dev_tone.npz"] != DEV or prior.MODEL != BACKBONE
        or config["backbone"] != runtime.data.FROZEN or prior.ROWS != ROWS
        or runtime.data.qd.vocabulary_pins() != TOKENIZER
    ):
        raise ValueError("Changed P40 authority or tokenizer")
    prompts = _prompts(prior._verified(Path("out/encoder_v6/tone/dev_tone.npz"), DEV))
    bundle = Path("out/synthesis/accelerate")
    voices = Path("out/encoder_v6/speech_home/.cache/adaptive-s2s/kokoro/voices-v1.0.bin")
    for name, sha in ACCELERATE.items():
        _verify(bundle / name, sha)
    _verify(voices, VOICE)
    check_guard(guard)
    from inkling_duplex.tone_attention_apple import AttentionGenerator, require_precision

    with runtime.lease("mlx"):
        require_precision()
        render, _, stops = runtime.data.tokenizer()
        if tuple(stops) != STOPS:
            raise ValueError("Unexpected P40 stopping ids")
        voice = _CPUVoice(cpu_bundle=bundle, voices_path=voices, cpu_threads=1)
        state = prior._checkpoint(auth, "context")
        check_guard(guard)
        generator = AttentionGenerator(runtime.reply.load_decoder("mlx"), state, mode="context")
        try:
            return _native(generator, render.args[0], voice, prompts, guard, emit, setup, "m5_mlx")
        finally:
            generator.invalidate()


class _T4Generator:
    def __init__(self, lm, checkpoint):
        import torch
        from inkling_duplex.tone_attention import ToneAttention

        if type(checkpoint) is not bytes or hashlib.sha256(checkpoint).hexdigest() != CONTEXT:
            raise ValueError("Unexpected P40 checkpoint")
        weight = lm.get_input_embeddings().weight
        self.device = weight.device
        if (
            self.device.type != "cuda" or "T4" not in torch.cuda.get_device_name(self.device)
            or weight.dtype != torch.float16 or weight.shape != (248320, 1024)
            or lm.get_output_embeddings().weight is not weight
            or getattr(lm.get_output_embeddings(), "bias", None) is not None
            or any(layer.training for layer in lm.modules()) or any(p.requires_grad for p in lm.parameters())
            or version("transformers") != "5.27.1"
        ):
            raise ValueError("Expected frozen tied native T4 FP16 Qwen")
        self.lm = lm
        self.adapter = ToneAttention(lm).eval().requires_grad_(False)
        self.adapter.load_state_dict(torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True))
        self.adapter.to(self.device)
        self.adapter.validate()

    @contextmanager
    def stream(self, prompt, code, stops, cap):
        import torch

        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            view = self.adapter.bind(self.lm, torch.tensor([code], device=self.device))
            stream = self._events(view, prompt, stops, cap)
            try:
                yield stream
            finally:
                stream.close()

    def _events(self, view, prompt, stops, cap):
        import torch

        embed, head = view.get_input_embeddings(), view.get_output_embeddings()
        ids = torch.tensor([prompt], device=self.device)
        cache = None
        for index in range(cap):
            output = view.model(inputs_embeds=embed(ids), use_cache=True, cache=cache)
            cache = output.cache
            if cache is None:
                raise ValueError("Missing native T4 cache")
            logits = head(output.last_hidden_state[:, -1])
            if logits.shape != (1, 248320) or logits.dtype != torch.float16:
                raise ValueError("Unexpected T4 logits")
            choice = torch.where(torch.isfinite(logits).all(), logits.argmax(), -1)
            token = int(choice.item())
            if token < 0:
                raise FloatingPointError("Nonfinite T4 logits")
            stop = token in stops
            reason = "stop" if stop else "length" if index + 1 == cap else None
            yield SimpleNamespace(token_id=token, index=index, is_stop=stop, finish_reason=reason)
            if reason:
                return
            ids = choice.view(1, 1)


def run_t4(lm, vocab, *, backbone_sha, tokenizer_pins, checkpoint, dev, model_path, voices_path, guard, emit):
    check_guard(guard)
    setup = perf_counter_ns()
    if backbone_sha != BACKBONE or tokenizer_pins != TOKENIZER:
        raise ValueError("Changed T4 backbone or vocabulary")
    prompts = _prompts(dev)
    _verify(model_path, ONNX)
    _verify(voices_path, VOICE)
    voice = _CPUVoice(model_path=model_path, voices_path=voices_path, cpu_threads=1)
    generator = _T4Generator(lm, checkpoint)
    return _native(generator, vocab, voice, prompts, guard, emit, setup, "t4_singleton_preloaded")

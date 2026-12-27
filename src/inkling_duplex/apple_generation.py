import json
from time import perf_counter

import torch

from .qwen_audio_bridge import (
    QWEN35_AUDIO_END_ID,
    QWEN35_AUDIO_PAD_ID,
    QWEN35_AUDIO_START_ID,
)


@torch.inference_mode()
def audio_span(prompt, width, bridge=None, slots=None, zero=False):
    if (
        prompt.ndim != 2
        or prompt.shape[0] != 1
        or not prompt.numel()
        or prompt.dtype not in (torch.int32, torch.int64)
        or torch.any(prompt < 0)
    ):
        raise ValueError("Expected one unpadded token sequence")
    tokens = prompt[0].tolist()
    start, pad, end = QWEN35_AUDIO_START_ID, QWEN35_AUDIO_PAD_ID, QWEN35_AUDIO_END_ID
    if bridge is None:
        if slots is not None or zero or {start, pad, end}.intersection(tokens):
            raise ValueError("Unmatched audio prefix")
        return None
    if slots is None or bridge.cfg.embedding != width or bridge.cfg.pad != pad:
        raise ValueError("Incompatible acoustic prefix")
    count = tokens.count(pad)
    if not count or tokens.count(start) != 1 or tokens.count(end) != 1:
        raise ValueError("Expected a single audio span")
    first = tokens.index(start) + 1
    if tokens[first : first + count + 1] != [pad] * count + [end]:
        raise ValueError("Audio tokens must be consecutive and delimited")
    blank = torch.zeros(1, len(tokens), width, dtype=torch.float16)
    projected = bridge.inject(prompt, blank, slots, zero=zero)
    if not torch.isfinite(projected).all():
        raise ValueError("Nonfinite audio embeddings")
    return first, projected[:, first : first + count].contiguous().numpy()


def greedy_ids(step, stops, limit):
    if not stops or limit < 1:
        raise ValueError("Expected stop tokens and a positive generation limit")
    result = []
    start = perf_counter()
    last = None
    for i in range(limit):
        last = step(last)
        if not i:
            first = perf_counter() - start
        result.append(last)
        if last in stops:
            break
    return result, first, perf_counter() - start


class AppleDecoder:
    def __init__(self, model):
        self.text = model.language_model
        self.backbone = self.text.model
        self.width = self.text.args.hidden_size
        self.vocab = self.text.args.vocab_size
        self.classifier = (
            self.backbone.embed_tokens.as_linear
            if self.text.args.tie_word_embeddings
            else self.text.lm_head
        )

    @classmethod
    def load(cls, folder, weights):
        import mlx.core as mx
        from mlx_lm.models.qwen3_5 import Model, ModelArgs

        config = json.loads((folder / "config.json").read_bytes())
        if config["model_type"] != "qwen3_5" or len(weights) != 1:
            raise ValueError("Expected one dense Qwen3.5 checkpoint")
        model = Model(ModelArgs.from_dict(config))
        tensors = mx.load(str(folder / weights[0]))
        text = {
            name: value.astype(mx.float16 if model.cast_predicate(name) else mx.float32)
            for name, value in tensors.items()
            if not name.startswith(("model.visual.", "vision_tower."))
        }
        model.load_weights(list(model.sanitize(text).items()), strict=True)
        model.eval()
        model.freeze()
        mx.eval(model.parameters())
        return cls(model)

    def prefix(self, prompt, pad, bridge=None, slots=None, zero=False):
        import mlx.core as mx

        span = audio_span(prompt, self.width, bridge, slots, zero)
        if torch.any((prompt >= self.vocab) | (prompt == pad)):
            raise ValueError("Prompt contains a padded or invalid token")
        ids = mx.array(prompt.to(torch.int32).cpu().numpy())
        if span is None:
            return ids, None
        first, soft = span
        base = self.backbone.embed_tokens(ids)
        return ids, mx.concatenate(
            (base[:, :first], mx.array(soft).astype(base.dtype), base[:, first + soft.shape[1] :]),
            axis=1,
        )

    def advance(self, ids, cache, embeddings=None):
        hidden = self.backbone(ids, cache=cache, input_embeddings=embeddings)
        return self.classifier(hidden[:, -1])

    def generate(self, prompt, pad, stops, limit, **features):
        import mlx.core as mx

        start = perf_counter()
        ids, embeddings = self.prefix(prompt, pad, **features)
        cache = self.text.make_cache()
        setup = perf_counter() - start

        def step(last):
            if last is None:
                logits = self.advance(ids, cache, embeddings)
            else:
                logits = self.advance(mx.array([[last]], dtype=mx.int32), cache)
            choice = mx.argmax(logits, axis=-1)
            valid = mx.all(mx.isfinite(logits))
            mx.eval(choice, valid)
            if not valid.item():
                raise FloatingPointError("Non-finite generation logits")
            return choice.item()

        tokens, first, elapsed = greedy_ids(step, stops, limit)
        return tokens, first + setup, elapsed + setup

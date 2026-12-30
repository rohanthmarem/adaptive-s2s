from __future__ import annotations

from .integrity import bits, check_weights, require
from .policy import CLIP, VOCAB


class Weights:
    def __init__(self, native, tensors):
        from mlx_lm.models.qwen3_5 import DecoderLayer

        mx = native._mx
        text = native._decoder.text
        self.bytes = check_weights(tensors, mx.float16)
        self.embed = text.model.embed_tokens
        self.eps = text.args.rms_norm_eps
        require(self.eps == 1e-6 and text.args.full_attention_interval == 4 and text.args.tie_word_embeddings
                and tuple(self.embed.weight.shape) == (VOCAB, 1024) and self.embed.weight.dtype == mx.float16,
                "mtp_backbone")
        prefix = "mtp.layers.0."
        arrays = {k: v + 1.0 if v.ndim == 1 else v for k, v in tensors.items()}
        self.layer = DecoderLayer(text.args, 3)
        self.layer.load_weights([(k[len(prefix):], v) for k, v in arrays.items() if k.startswith(prefix)], strict=True)
        self.layer.eval()
        self.layer.freeze()
        require(not self.layer.is_linear and not self.layer.training, "mtp_attention_type")
        self.embedding = arrays["mtp.pre_fc_norm_embedding.weight"]
        self.hidden = arrays["mtp.pre_fc_norm_hidden.weight"]
        self.fc = arrays["mtp.fc.weight"]
        self.norm = arrays["mtp.norm.weight"]
        self.clipped = self.embed.weight[:CLIP]
        mx.eval(self.layer.parameters(), self.norm, self.fc, self.hidden, self.embedding, self.clipped)
        require(check_weights(arrays, mx.float16) == self.bytes, "mtp_precision")


def greedy(mx, logits, width):
    require(tuple(logits.shape) == (1, width) and logits.dtype == mx.float16, "draft_extent")
    chosen, finite = mx.argmax(logits, axis=-1), mx.all(mx.isfinite(logits))
    mx.eval(chosen, finite)
    if not finite.item():
        raise FloatingPointError("Nonfinite MTP output")
    return int(chosen.item())


class Draft:
    def __init__(self, target, weights, width, audit):
        from mlx_lm.models.cache import KVCache

        require(width in (CLIP, VOCAB), "changed_draft_head")
        self.target, self.weights, self.width = target, weights, width
        self.cache = KVCache()
        self.audit = audit
        self.counterfactual = []

    def next_id(self, shifts):
        from mlx_lm.models.base import create_attention_mask

        mx, w = self.target.mx, self.weights
        self.target.lease._check()
        ids = [token for _, tokens in shifts for token in tokens]
        n = len(ids)
        require(n > 0 and self.cache.offset + n == self.target.offset
                and (self.cache.offset == 0 or n in (1, 2))
                and all(tuple(hidden.shape) == (1, len(tokens), 1024) for hidden, tokens in shifts),
                "unverified_mtp_shift")
        embedded = w.embed(mx.array([ids], dtype=mx.int32))
        hidden = shifts[0][0] if len(shifts) == 1 else mx.concatenate([h for h, _ in shifts], axis=1)
        embedding = mx.fast.rms_norm(embedded, w.embedding, w.eps)
        previous = mx.fast.rms_norm(hidden, w.hidden, w.eps)
        inputs = mx.concatenate((embedding, previous), axis=-1) @ w.fc.T
        mask = create_attention_mask(inputs, self.cache)
        output = w.layer(inputs, mask=mask, cache=self.cache)
        last = mx.fast.rms_norm(output[:, -1], w.norm, w.eps)
        require(self.cache.offset == self.target.offset and tuple(last.shape) == (1, 1024), "mtp_cache")
        matrix = w.clipped if self.width == CLIP else w.embed.weight
        logits = last @ matrix.T
        choice = greedy(mx, logits, self.width)
        if self.audit:
            clipped = logits if self.width == CLIP else last @ w.clipped.T
            full = logits if self.width == VOCAB else last @ w.embed.weight.T
            pair = greedy(mx, clipped, CLIP), greedy(mx, full, VOCAB)
            require(bits(clipped, full[:, :CLIP]) and choice == pair[int(self.width == VOCAB)], "draft_prefix")
            self.counterfactual.append(pair)
        self.target.lease._check()
        return choice

    def close(self):
        self.cache = self.weights = self.target = None


def agreement(heads, checks, observed):
    counts = dict(both=0, clip_only=0, full_only=0, neither=0, target_outside=0, full_outside=0)
    for (clipped, full), entry in zip(heads, checks, strict=True):
        target = observed[entry["after"]]
        require(0 <= clipped < CLIP and 0 <= target < VOCAB and 0 <= full < VOCAB
                and (full >= CLIP or clipped == full), "draft_prefix_choice")
        category = ("neither", "clip_only", "full_only", "both")[int(clipped == target) + 2 * int(full == target)]
        counts[category] += 1
        counts["target_outside"] += target >= CLIP
        counts["full_outside"] += full >= CLIP
    return counts

from __future__ import annotations

from copy import copy

from .integrity import bits, checked, compare, fork, require
from .policy import Branch, VOCAB


class Prepared:
    def __init__(self, original, rows, values):
        self.weight = original.weight
        self.pairs = iter(zip(rows, values, strict=True))
        self.calls = 0

    def __call__(self, x):
        expected, result = next(self.pairs)
        require(x is expected, "projection_input")
        self.calls += 1
        return result


def projection(lease, engine, layer, rows):
    from inkling_duplex.tone_attention_apple import _Projection

    conditioned = isinstance(layer, _Projection)
    original = layer._base if conditioned else layer
    require(not original.training and getattr(original, "bias", None) is None, "dense_projection")
    values = engine(original.weight, *rows)
    if not conditioned:
        return values
    require(layer._lease() is lease, "projection_owner")
    proxy = copy(layer)
    proxy._base = Prepared(original, rows, values)
    index = lease._next
    left = proxy(rows[0])
    lease._next = index
    right = proxy(rows[1])
    require(lease._next == index + 1 and proxy._base.calls == 2, "paired_modulation")
    return left, right


def attention(lease, engine, block, rows, entry):
    from inkling_duplex.tone_attention_apple import _private_copy
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    if block.is_linear:
        source = block.linear_attn
        names, output = ("in_proj_qkv", "in_proj_z"), "out_proj"
        make_mask = create_ssm_mask
        require(source.sharding_group is None, "sharded_delta")
    else:
        source = block.self_attn
        names, output = ("q_proj", "k_proj", "v_proj"), "o_proj"
        make_mask = create_attention_mask
    view = _private_copy(source)
    for name in names:
        layer = getattr(source, name)
        result = projection(lease, engine, layer, rows)
        setattr(view, name, Prepared(getattr(layer, "_base", layer), rows, result))
    setattr(view, output, lambda x: x)
    first = fork(entry)
    left = view(rows[0], mask=make_mask(rows[0], first), cache=first)
    second = fork(first)
    right = view(rows[1], mask=make_mask(rows[1], second), cache=second)
    require(all(getattr(view, name).calls == 2 for name in names), "attention_dispatch")
    return projection(lease, engine, getattr(source, output), (left, right)), (first, second)


def paired(lease, engine, current, draft):
    from inkling_duplex.tone_attention_apple import _SITES
    from mlx_lm.models.activations import swiglu

    lease._check()
    require(lease._started and not lease._busy and lease._code is not None, "inactive_lease")
    lease._busy = True
    try:
        lease._shape, lease._next = (1, 1), 0
        mx = lease._mx
        model = lease._decoder.backbone
        embed = model.embed_tokens
        require(lease._decoder.classifier == embed.as_linear and model.pipeline_size == 1, "untied_target")
        xs = [embed(mx.array([[token]], dtype=mx.int32)) for token in (current, draft)]
        branches = ([], [])
        initial = engine.calls
        for i, (block, cache) in enumerate(zip(model.layers, lease._cache, strict=True)):
            require(block.is_linear == (i % 4 != 3), "block_order")
            lease._check()
            norm = [block.input_layernorm(x) for x in xs]
            result, states = attention(lease, engine, block, norm, cache)
            for branch, entry in zip(branches, states, strict=True):
                branch.append(entry)
            hs = [x + y for x, y in zip(xs, result, strict=True)]
            norm = [block.post_attention_layernorm(x) for x in hs]
            gate = projection(lease, engine, block.mlp.gate_proj, norm)
            up = projection(lease, engine, block.mlp.up_proj, norm)
            active = [swiglu(g, u) for g, u in zip(gate, up, strict=True)]
            down = projection(lease, engine, block.mlp.down_proj, active)
            xs = [h + y for h, y in zip(hs, down, strict=True)]
        hidden = [model.norm(x) for x in xs]
        logits = engine(embed.weight, hidden[0][:, -1], hidden[1][:, -1])
        lease._check()
        require(lease._next == len(_SITES) == 4 and engine.calls - initial == 151, "paired_coverage")
        return tuple(zip(logits, hidden, branches, strict=True))
    finally:
        lease._busy = False


def tapped(owner, code):
    from inkling_duplex.apple_generation import AppleDecoder
    from scripts.reasoning_audio_repair.slim_pilot import bind

    class Tapped(AppleDecoder):
        def advance(self, ids, cache, embeddings=None):
            forward = self.backbone

            def capture(*args, **kwargs):
                self.hidden = forward(*args, **kwargs)
                return self.hidden

            with bind(self, "backbone", capture):
                return super().advance(ids, cache, embeddings)

    lease = owner.lease(code)
    require(type(lease._decoder) is AppleDecoder and owner._mode == "context", "unregistered_target")
    view = Tapped.__new__(Tapped)
    vars(view).update(vars(lease._decoder))
    lease._decoder = view
    return lease


def scalar(lease, tokens):
    logits = lease.advance(lease._mx.array([tokens], dtype=lease._mx.int32))
    hidden = lease._decoder.hidden
    lease._decoder.hidden = None
    return logits, hidden, lease._cache


class Target:
    def __init__(self, owner, code, engine, audit):
        self.owner, self.engine, self.mx = owner, engine, owner._mx
        self.vocab = owner.vocab
        self.lease = tapped(owner, code)
        self._text = self.lease._text
        self.shadow = tapped(owner, code) if audit else None
        self.offset = 0
        self.proof = dict(rows=0, commits=0, logits=0, hidden_positions=0, state_tensors=0, discards=0,
                          invalidations=0, finite=False, released=False)

    def reference(self, tokens, outputs, length):
        if not self.shadow:
            return None
        logits, hidden, state = outputs
        native, expected, cache = scalar(self.shadow, tokens)
        checked(native, expected, len(tokens), self.mx.float16)
        self.mx.eval(native, expected)
        require(bits(logits, native) and bits(hidden, expected), "all_vocab_or_hidden_mismatch")
        count = compare(state, cache, length, bits, self.mx.eval)
        self.proof["state_tensors"] += count
        self.proof["rows"] += 1
        self.proof["logits"] += VOCAB
        self.proof["hidden_positions"] += len(tokens)
        return cache

    def choose(self, batches, positions):
        mx = self.mx
        selected = []
        for (logits, hidden, _), size in zip(batches, positions, strict=True):
            checked(logits, hidden, size, mx.float16)
            selected.append((mx.argmax(logits, axis=-1), mx.all(mx.isfinite(logits)) & mx.all(mx.isfinite(hidden))))
        mx.eval(*[t for pair in selected for t in pair])
        self.lease._check()
        if not all(ok.item() for _, ok in selected):
            raise FloatingPointError("Nonfinite P40 target")
        return [int(token.item()) for token, _ in selected]

    def prefill(self, tokens, cache):
        require(self.offset == 0 and self.lease._cache is None and len(cache) == 24, "fresh_target")
        self.lease._cache = cache
        return self.advance(tokens, cache)

    def single(self, token, cache):
        return self.advance([token], cache)

    def advance(self, tokens, cache):
        require(cache is self.lease._cache, "target_cache")
        outputs = scalar(self.lease, tokens)
        choice, = self.choose((outputs,), (len(tokens),))
        reference = self.reference(tokens, outputs, self.offset + len(tokens))
        return Branch(choice, outputs[1], cache, reference)

    def pair(self, token, guess, cache):
        require(cache is self.lease._cache and self.offset > 0, "target_cache")
        a, b = paired(self.lease, self.engine, token, guess)
        first, second = self.choose((a, b), (1, 1))
        before = self.reference([token], a, self.offset + 1)
        if self.shadow:
            self.shadow._cache = [fork(v) for v in before]
        after = self.reference([guess], b, self.offset + 2)
        return Branch(first, a[1], a[2], before), Branch(second, b[1], b[2], after)

    def committed(self, branch, cache):
        self.offset += branch.hidden.shape[1]
        require(cache is self.lease._cache and len(cache) == 24
                and all(c.offset == self.offset for c in cache[3::4]), "committed_offset")
        if self.shadow:
            self.shadow._cache = branch.oracle
            self.proof["state_tensors"] += compare(cache, self.shadow._cache, self.offset, bits, self.mx.eval)
            self.proof["commits"] += 1

    def close(self):
        if self.shadow:
            self.shadow.close()
            self.proof["discards"] = self.proof["rows"] - self.proof["commits"]
            self.proof["finite"] = True
        self.lease.close()
        self.owner.invalidate()
        self.proof["invalidations"] += 1
        self.proof["released"] = all(s is None or (s._cache is None and s._decoder is None)
                                     for s in (self.lease, self.shadow))
        require(self.proof["released"], "retained_lease")
        self.owner = self._text = None

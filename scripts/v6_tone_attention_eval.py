import torch
from torch import nn
from torch.nn import functional as F

from inkling_duplex import tone_attention as tone


_TRAINED = ("context", "shuffled", "shared")
OUTPUTS = (*_TRAINED, "final_only", "zero")
_LAYERS = (19, 23)
_ROWS = 17


def _pack(base, branches):
    if any(
        p.A.device != base.weight.device
        or p.width != base.in_features
        or p.size != base.out_features
        for p in branches
    ):
        raise ValueError("Expected adapter weights matching the attention projection")
    a = torch.stack([p.A for p in branches]).transpose(1, 2)
    b = torch.stack([p.B for p in branches]).transpose(1, 2)
    gain = torch.stack([1 + (p.G - p.G.mean(0)) for p in branches])
    gain[2].fill_(1)
    return a, b, gain[:, :, None, :]


class _Projection(nn.Module):
    def __init__(self, base, packed, prefix):
        super().__init__()
        self.base = base
        self.a, self.b, self.gain = packed
        self.prefix = prefix
        self.training = False

    def forward(self, x):
        if x.ndim != 3 or len(x) != _ROWS or x.size(1) <= self.prefix:
            raise ValueError("Expected 17 causal rows extending beyond the shared prefix")
        y = self.base(x)
        time = x.size(1)
        groups = x[:16].float().reshape(4, 4 * time, -1)
        features = torch.bmm(groups, self.a).view(4, 4, time, -1)
        scaled = features * self.gain
        if self.prefix:
            scaled[3, :, : self.prefix].copy_(features[3, :, : self.prefix])
        delta = torch.bmm(scaled.flatten(1, 2), self.b).view(16, time, -1)
        y[:16].copy_(delta.add_(y[:16]))
        return y


def _lengths(rows, vocab):
    if (
        not isinstance(rows, torch.Tensor)
        or rows.device.type != "cpu"
        or rows.dtype != torch.long
        or not rows.numel()
        or rows.min() < -1
        or rows.max() >= vocab
        or (rows[..., 0] < 0).any()
        or ((rows[..., :-1] < 0) & (rows[..., 1:] >= 0)).any()
    ):
        raise ValueError("Expected nonempty CPU token sequences with -1 suffixes")
    return (rows >= 0).sum(-1)


def _outputs(values, bounds):
    if not torch.isfinite(torch.stack(bounds)).all():
        raise ValueError("Nonfinite logits")
    cpu = values.cpu()
    return dict(zip(OUTPUTS[:-1], cpu[:16].split(4), strict=True)) | {
        "zero": cpu[16:].repeat_interleave(4, dim=0)
    }


class AttentionEvaluator:
    def __init__(self, lm, adapters, *, stops, cap=192, chunk=64):
        self.embed = lm.get_input_embeddings()
        self.head = lm.get_output_embeddings()
        self.device = self.embed.weight.device
        self.vocab = len(self.embed.weight)
        if (
            self.head.weight is not self.embed.weight
            or self.head.weight.dtype != torch.float16
            or getattr(self.head, "bias", None) is not None
            or not isinstance(stops, (list, tuple))
            or len(stops) != 2
            or any(type(i) is not int or not 0 <= i < self.vocab for i in stops)
            or stops[0] == stops[1]
            or type(cap) is not int
            or not 1 <= cap <= 192
            or type(chunk) is not int
            or not 1 <= chunk <= 64
            or set(adapters) != set(_TRAINED)
        ):
            raise ValueError("Invalid frozen decoder, arms, stop IDs or scoring bounds")
        for adapter in adapters.values():
            if (
                not isinstance(adapter, tone.ToneAttention)
                or adapter.training
                or adapter.layers != _LAYERS
                or adapter.rank != 4
                or any(p.requires_grad for p in adapter.parameters())
            ):
                raise ValueError("Expected frozen evaluation-mode rank-four adapters")
            adapter.validate()
        self.stops, self.cap, self.chunk = tuple(stops), cap, chunk
        self.model = lm.model
        self.attentions = dict(tone._attention_layers(lm, _LAYERS))
        self.packed = {
            (i, name): _pack(
                getattr(attention, name),
                [adapters[k].projections[f"{i}_{name}"] for k in (*_TRAINED, "context")],
            )
            for i, attention in self.attentions.items()
            for name in tone._PROJECTIONS
        }
        self.decode = self._decoder(0)

    def _decoder(self, prefix):
        layers = {}
        for i, attention in self.attentions.items():
            projections = {
                name: _Projection(getattr(attention, name), self.packed[i, name], prefix)
                for name in tone._PROJECTIONS
            }
            wrapped = tone._view(attention, projections)
            layers[str(i)] = tone._view(self.model.layers[i], {"self_attn": wrapped})
        return tone._view(self.model, {"layers": tone._view(self.model.layers, layers)})

    def _prompt(self, prompt):
        if not isinstance(prompt, torch.Tensor) or prompt.ndim != 1:
            raise ValueError("Expected one prompt")
        n = int(_lengths(prompt, self.vocab))
        return prompt[:n].to(self.device), self._decoder(n - 1)

    @torch.no_grad()
    def greedy(self, prompt):
        q, model = self._prompt(prompt)
        emitted = q.new_full((_ROWS, self.cap), -1)
        done = torch.zeros(_ROWS, dtype=torch.bool, device=self.device)
        bounds = []
        cache = None
        ids = q[None].expand(_ROWS, -1)
        with torch.autocast(self.device.type, enabled=False):
            for position in range(self.cap):
                out = model(inputs_embeds=self.embed(ids), use_cache=True, cache=cache)
                cache = out.cache
                if cache is None:
                    raise ValueError("Missing incremental cache")
                logits = self.head(out.last_hidden_state[:, -1])
                bounds.extend(torch.aminmax(logits))
                token = logits.argmax(-1)
                emitted[:, position] = token.masked_fill(done, -1)
                done |= (token == self.stops[0]) | (token == self.stops[1])
                if done.all():
                    break
                model, ids = self.decode, token[:, None]
        return _outputs(emitted, bounds)

    @torch.no_grad()
    def score(self, prompt, targets):
        if not isinstance(targets, torch.Tensor) or targets.shape != (4, self.cap):
            raise ValueError("Expected four right-padded teacher answers")
        lengths = _lengths(targets, self.vocab)
        if (
            lengths.min() < 2
            or (targets.gather(1, lengths[:, None] - 1) != self.stops[0]).any()
            or (targets == self.stops[0]).sum() != 4
            or (targets == self.stops[1]).any()
        ):
            raise ValueError("Each answer must end with one true stop after ordinary tokens")
        q, model = self._prompt(prompt)
        scores = torch.zeros((_ROWS, 4, self.cap), device=self.device, dtype=torch.float32)
        bounds = []
        with torch.autocast(self.device.type, enabled=False):
            for j, length in enumerate(lengths.tolist()):
                answer = targets[j, :length].to(self.device)
                ids = torch.cat((q, answer[:-1]))[None].expand(_ROWS, -1)
                out = model(inputs_embeds=self.embed(ids), use_cache=False)
                hidden = out.last_hidden_state[:, len(q) - 1 :]
                flat = hidden.reshape(_ROWS * length, -1)
                gold = answer.repeat(_ROWS)
                logp = scores.new_empty(len(gold))
                for start in range(0, len(gold), self.chunk):
                    section = slice(start, start + self.chunk)
                    logits = self.head(flat[section]).float()
                    bounds.extend(torch.aminmax(logits))
                    selected = F.log_softmax(logits, -1).gather(1, gold[section, None])
                    logp[section] = selected[:, 0]
                    del logits
                scores[:, j, :length] = logp.view(_ROWS, length)
                del out, hidden, flat
        return _outputs(scores, bounds)

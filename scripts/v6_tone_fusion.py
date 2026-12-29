import torch
from torch.nn import functional as F

from inkling_duplex.tone_attention import ToneAttention
from inkling_duplex.tone_readout import ToneReadout

if __package__:
    from .v6_tone_cache import lengths, tied
else:
    from v6_tone_cache import lengths, tied


OUTPUTS = ("fusion", "shifted", "p40")
STOPS = (248046, 248044)
_CODES = 4
_ROWS = _CODES * len(OUTPUTS)


def _check_models(attention, readout, width, size):
    if (
        not isinstance(attention, ToneAttention)
        or attention.layers != (19, 23)
        or attention.rank != 4
        or not isinstance(readout, ToneReadout)
        or readout.static
        or readout.A.shape != (8, width)
        or readout.b.shape != (8,)
        or readout.B.shape != (size, 8)
        or readout.G.shape != (_CODES, 8)
        or any(m.training for layer in (attention, readout) for m in layer.modules())
        or any(p.requires_grad for layer in (attention, readout) for p in layer.parameters())
    ):
        raise ValueError("Expected frozen P40 attention and contextual P36 readout")


def _check_support(support, stops, vocab, width):
    if (
        not isinstance(stops, (tuple, list))
        or len(stops) != 2
        or any(type(s) is not int or not 0 <= s < vocab for s in stops)
        or stops[0] == stops[1]
        or not isinstance(support, torch.Tensor)
        or support.device.type != "cpu"
        or support.ndim != 1
        or support.dtype != torch.long
        or not 0 < len(support) < vocab
        or support.min() < 0
        or support.max() >= min(vocab, STOPS[1])
        or len(support.unique()) != len(support)
        or (support == stops[0]).any()
        or (support == stops[1]).any()
        or (vocab == 248320 and (width != 1024 or len(support) != 4096 or tuple(stops) != STOPS))
    ):
        raise ValueError("Expected the original ordered lexical support and two excluded stops")


def _project(base, residual):
    relative = base - base.amax(-1, keepdim=True)
    half = residual * 0.5
    centered = half - half.amax(-1, keepdim=True)
    prior = relative.logsumexp(-1, keepdim=True)
    pooled = (relative + centered).logsumexp(-1, keepdim=True)
    return centered + (prior - pooled)


def _outputs(values, bounds):
    valid = torch.isfinite(torch.stack(bounds)).all()
    if values.is_floating_point():
        valid &= values.amax() <= 1e-5
    if not valid:
        raise ValueError("Invalid fusion logits, corrections or token log probabilities")
    return dict(zip(OUTPUTS, values.cpu().unbind(), strict=True))


class FusionEvaluator:
    def __init__(self, lm, attention, readout, support, *, stops=STOPS, cap=192, chunk=64):
        if type(cap) is not int or not 1 <= cap <= 192:
            raise ValueError("Expected a reply cap between 1 and 192")
        if type(chunk) is not int or not 1 <= chunk <= 64:
            raise ValueError("Expected projection slices between 1 and 64 rows")
        self.head = tied(lm)
        self.embed = lm.get_input_embeddings()
        self.vocab, self.width = self.head.weight.shape
        self.device = self.head.weight.device
        _check_support(support, stops, self.vocab, self.width)
        _check_models(attention, readout, self.width, len(support))
        readout.validate(self.head.weight[:1])
        self.readout = readout
        self.support = support.to(self.device, copy=True)
        self.position = self.support.new_full((self.vocab,), -1)
        self.position[self.support] = torch.arange(len(support), device=self.device)
        self.stops, self.cap, self.chunk = tuple(stops), cap, chunk
        codes = torch.arange(_CODES, device=self.device)
        self.readout_codes = torch.stack((codes, (codes + 1) % _CODES))
        self.rows = torch.arange(chunk, device=self.device)
        self.teacher = attention.bind(lm, codes).model
        self.decode = attention.bind(lm, codes.repeat(len(OUTPUTS))).model

    def _prompt(self, prompt):
        if not isinstance(prompt, torch.Tensor) or prompt.ndim != 1 or len(prompt) > 224:
            raise ValueError("Expected a single P36 prompt")
        n = int(lengths(prompt, self.vocab))
        return prompt[:n].to(self.device)

    def _states(self, out, ids):
        hidden = out.last_hidden_state
        if hidden.shape != (*ids.shape, self.width) or hidden.dtype != torch.float16:
            raise ValueError("Expected one FP16 causal state per supplied token")
        return hidden

    def _logits(self, hidden):
        logits = self.head(hidden)
        if logits.shape != (len(hidden), self.vocab) or logits.dtype != torch.float16:
            raise ValueError("Expected the native full-vocabulary FP16 projection")
        return logits.float()

    def _bias(self, hidden, logits, codes):
        residual = self.readout(hidden)[self.rows[:len(hidden)], codes]
        return _project(logits.index_select(1, self.support), residual)

    def _teacher_logp(self, hidden, answer, bounds):
        states = hidden.flatten(0, 1)
        gold = answer.repeat(_CODES)
        codes = self.readout_codes.repeat_interleave(len(answer), dim=1)
        result = torch.empty((len(OUTPUTS), len(gold)), dtype=torch.float32, device=self.device)
        for start in range(0, len(gold), self.chunk):
            part = slice(start, start + self.chunk)
            block = states[part]
            logits = self._logits(block)
            bounds.extend(torch.aminmax(logits))
            target = gold[part]
            raw = F.log_softmax(logits, -1).gather(1, target[:, None]).flatten()
            bias = self._bias(block, logits, codes[:, part])
            bounds.extend(torch.aminmax(bias))
            place = self.position[target]
            shift = bias[:, self.rows[:len(block)], place.clamp_min(0)]
            result[:2, part] = raw + shift.masked_fill(place < 0, 0)
            result[2, part] = raw
            del logits, bias
        return result.view(len(OUTPUTS), _CODES, len(answer))

    @torch.inference_mode()
    def score(self, prompt, targets):
        if not isinstance(targets, torch.Tensor) or targets.shape != (_CODES, self.cap):
            raise ValueError("Expected four right-padded teacher answers")
        sizes = lengths(targets, self.vocab)
        if (
            sizes.min() < 2
            or (targets.gather(1, sizes[:, None] - 1) != self.stops[0]).any()
            or (targets == self.stops[0]).sum() != _CODES
            or (targets == self.stops[1]).any()
            or ((targets >= STOPS[1]) & (targets != self.stops[0])).any()
        ):
            raise ValueError("Expected ordinary tokens and one final primary stop per answer")
        q = self._prompt(prompt)
        scores = torch.zeros(
            (len(OUTPUTS), _CODES, _CODES, self.cap), device=self.device, dtype=torch.float32
        )
        bounds = []
        with torch.autocast(self.device.type, enabled=False):
            for j, n in enumerate(sizes.tolist()):
                answer = targets[j, :n].to(self.device)
                ids = torch.cat((q, answer[:-1]))[None].expand(_CODES, -1)
                out = self.teacher(inputs_embeds=self.embed(ids), use_cache=False)
                hidden = self._states(out, ids)[:, len(q) - 1:]
                scores[:, :, j, :n] = self._teacher_logp(hidden, answer, bounds)
                del out, hidden
        bounds.extend(torch.aminmax(scores))
        return _outputs(scores, bounds)

    def _greedy_ids(self, hidden, bounds):
        tokens = []
        for start in range(0, _ROWS, self.chunk):
            block = hidden[start:start + self.chunk]
            logits = self._logits(block)
            codes = self.readout_codes.flatten()[start:start + self.chunk]
            n = len(codes)
            if n:
                logits[:n, self.support] += self._bias(block[:n], logits[:n], codes)
            bounds.extend(torch.aminmax(logits))
            tokens.append(logits.argmax(-1))
            del logits
        return torch.cat(tokens)

    @torch.inference_mode()
    def greedy(self, prompt):
        q = self._prompt(prompt)
        emitted = q.new_full((_ROWS, self.cap), -1)
        done = torch.zeros(_ROWS, dtype=torch.bool, device=self.device)
        bounds = []
        cache = None
        ids = q[None].expand(_ROWS, -1)
        with torch.autocast(self.device.type, enabled=False):
            for t in range(self.cap):
                out = self.decode(inputs_embeds=self.embed(ids), use_cache=True, cache=cache)
                cache = out.cache
                if cache is None:
                    raise ValueError("Missing P40 incremental cache")
                token = self._greedy_ids(self._states(out, ids)[:, -1], bounds)
                emitted[:, t] = token.masked_fill(done, -1)
                done |= (token == self.stops[0]) | (token == self.stops[1])
                if done.all():
                    break
                ids = token[:, None]
        return _outputs(emitted.view(len(OUTPUTS), _CODES, self.cap), bounds)

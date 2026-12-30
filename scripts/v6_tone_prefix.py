import torch

if __package__:
    from .v6_tone_fusion import OUTPUTS, FusionEvaluator, _outputs
else:
    from v6_tone_fusion import OUTPUTS, FusionEvaluator, _outputs


OPENING = 32


class PrefixEvaluator(FusionEvaluator):
    def __init__(self, *args, opening=OPENING, **options):
        super().__init__(*args, **options)
        if type(opening) is not int or not 1 <= opening <= self.cap:
            raise ValueError("Invalid readout window")
        self.opening = opening

    def _teacher_logp(self, hidden, answer, bounds):
        values = super()._teacher_logp(hidden, answer, bounds)
        values[:2, :, self.opening:] = values[2, :, self.opening:]
        return values

    def _tokens(self, position, hidden, bounds):
        if position < self.opening:
            return self._greedy_ids(hidden, bounds)
        result = []
        for block in hidden.split(self.chunk):
            logits = self._logits(block)
            bounds.extend(torch.aminmax(logits))
            result.append(logits.argmax(-1))
            del logits
        return torch.cat(result)

    @torch.inference_mode()
    def greedy(self, prompt):
        batch = len(OUTPUTS) * 4
        ids = self._prompt(prompt)[None].expand(batch, -1)
        emitted = ids.new_full((batch, self.cap), -1)
        done = torch.zeros(batch, dtype=torch.bool, device=self.device)
        bounds = []
        cache = None
        with torch.autocast(self.device.type, enabled=False):
            for position in range(self.cap):
                out = self.decode(inputs_embeds=self.embed(ids), use_cache=True, cache=cache)
                cache = out.cache
                if cache is None:
                    raise ValueError("Missing incremental cache")
                token = self._tokens(position, self._states(out, ids)[:, -1], bounds)
                emitted[:, position] = token.masked_fill(done, -1)
                done |= (token == self.stops[0]) | (token == self.stops[1])
                if done.all():
                    break
                ids = token[:, None]
        return _outputs(emitted.view(len(OUTPUTS), 4, self.cap), bounds)

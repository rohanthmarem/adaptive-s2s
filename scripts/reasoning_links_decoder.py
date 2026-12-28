from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

from scripts import reasoning_binding_wire as wire


@dataclass(frozen=True)
class Decision:
    action: str
    route: str

    def __post_init__(self):
        wire.check(wire.valid_move(self.action, self.route), "decision")

    def marker(self, tokenizer, plan):
        if self.route == "abstain":
            return None
        return wire.marker_ids(tokenizer, plan)[wire.ACTIONS.index(self.action)]


def decide(lm, tokenizer, heads, temperatures, plan, template, *, facts, user, history, cue):
    import torch
    from scripts import reasoning_links_model as model

    wire.check(not lm.training and not heads.training, "model_mode")
    wire.check(cue is None or type(cue) is int and cue in (-1, 1), "invalid_pace")
    words = (facts, user, history)
    wire.public_words(words)
    frame = wire.render(tokenizer, template, words)
    feature = model.prefill(lm, [frame], plan["features"]["width"])[0]
    latest, sequence, lexical, middle = feature
    mask = torch.ones((1, len(sequence)), dtype=torch.bool, device=latest.device)
    dtype = next(lm.parameters()).dtype
    features = model.Features(sequence[None], mask, latest[None], lexical[None], middle[None].to(dtype))
    features.validate()
    return Decision(*model.select_one(heads, features, temperatures, cue, plan["calibration"]))


@contextmanager
def conditioned(lm, tokenizer, decision, plan, decoder_prompt, *, branch=None):
    wire.check(type(decision) is Decision, "decision_type")
    marker = decision.marker(tokenizer, plan)
    if marker is None:
        yield None
        return
    import torch

    wire.check(not lm.training and decoder_prompt and all(type(x) is int and x >= 0 for x in decoder_prompt),
               "decoder_prompt")
    with torch.no_grad():
        device = next(lm.parameters()).device
        prefix = torch.tensor([list(decoder_prompt)], device=device)
        prefill = lm.model(input_ids=prefix, use_cache=True)
        cache_name = "past_key_values" if hasattr(prefill, "past_key_values") else "cache"
        cache = getattr(prefill, cache_name, None)
        wire.check(cache is not None, "prefix_cache")
        action = torch.tensor([wire.ACTIONS.index(decision.action)], device=device)
        scope = nullcontext() if branch is None else branch.connected(lm, action=action, enabled=torch.ones_like(action))
        with scope:
            private_id = torch.tensor([[marker]], device=device)
            state = lm.model(input_ids=private_id, use_cache=True, **{cache_name: cache})
            wire.check(getattr(state, cache_name, None) is not None and state.last_hidden_state.shape[:2] == (1, 1),
                       "marker_cache")
            yield state

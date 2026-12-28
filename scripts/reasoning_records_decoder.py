from dataclasses import dataclass

from scripts import reasoning_binding_wire as wire
from scripts import reasoning_records_wire as records
from scripts.reasoning_links_decoder import Decision, conditioned


@dataclass(frozen=True)
class Memory:
    session: object
    contents: object
    index: str
    model: object


def write(lm, tok, heads, plan, *, history, session):
    import torch
    from scripts import reasoning_records_model as model

    wire.check(not heads.training and not lm.training and session is not None, "session")
    wire.public_words(("x", "y", history))
    with torch.no_grad():
        frame, _ = records.history_frame(tok, history, plan)
        end, lexical, middle, words = model.index_batch(lm, [frame])[0]
        mask = torch.ones((1, len(end)), dtype=torch.bool, device=end.device)
        x = model.Features(end[None], mask, torch.zeros_like(lexical)[None], lexical[None], middle[None], words[None])
        memory = heads.write(x, "records")
    return Memory(session, memory, wire.pin(history), heads)


def decide(lm, tok, heads, rules, plan, memory, *, facts, user, cue, session, confirmed):
    import torch
    from scripts import reasoning_records_model as model
    from scripts import reasoning_records_readout as policy

    wire.check(not lm.training and not heads.training and type(confirmed) is bool, "decision_mode")
    wire.check(cue is None or (type(cue) is int and cue in (-1, 1)), "cue")
    wire.public_words((facts, user, "x"))
    policy.validate(rules, plan)
    with torch.no_grad():
        latest = model.current_batch(lm, [records.current_frame(tok, facts, user, plan)])
        if not confirmed or cue is None or memory is None or session is not memory.session or memory.model is not heads:
            gate = (heads.gate(latest) / rules["temperatures"]["gate"]).softmax(-1)
            action, confident = model.base.choice(gate, plan["calibration"])
            if bool(confident[0]) and int(action[0]):
                return Decision(wire.ACTIONS[int(action[0]) - 1], "text")
            return Decision("abstain", "abstain")
        weights = policy.constants(rules, latest.device)
        return Decision(*policy.select(heads, memory.contents, latest, rules, weights, cue, plan))

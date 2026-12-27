from dataclasses import dataclass
from typing import Callable

if __package__:
    from .reasoning_note_retrieve import Excerpts, NoteIndex
    from .reasoning_note_units import integer
else:
    from reasoning_note_retrieve import Excerpts, NoteIndex
    from reasoning_note_units import integer


@dataclass(frozen=True, slots=True)
class TurnCost:
    block: Excerpts
    prompt_tokens: int
    envelope_tokens: int
    remaining_tokens: int


def select_for_turn(
    index: NoteIndex,
    question: str,
    *,
    rendered_count: Callable[[str], int],
    context_tokens: int,
    output_reserve: int,
    budget: int = 512,
    method: str = "near",
    threshold: float = 0.30,
) -> TurnCost:
    envelope = rendered_count("")
    counts = (context_tokens, output_reserve, budget, envelope)
    if not all(integer(n) for n in counts) or not min(context_tokens, budget):
        raise ValueError("Invalid context allocation")
    if envelope + budget + output_reserve > context_tokens:
        raise ValueError("Evidence budget exceeds the available turn")
    block = index.select(question, budget=budget, method=method, threshold=threshold)
    if block.status != "retrieved":
        return TurnCost(block, 0, envelope, context_tokens)
    used = rendered_count(block.content)
    if not integer(used) or used != envelope + block.tokens:
        raise ValueError("Rendered evidence changed the measured token boundaries")
    return TurnCost(block, used, envelope, context_tokens - used)

from inkling_duplex.llm import VOICE_PERSONA, Turn, render_prompt

if __package__:
    from .reasoning_note_context import select_for_turn
    from .reasoning_note_retrieve import NoteIndex
else:
    from reasoning_note_context import select_for_turn
    from reasoning_note_retrieve import NoteIndex


RESERVED = 160


def load_meter():
    if __package__:
        from .reasoning_branch_tokens import Vocabulary
    else:
        from reasoning_branch_tokens import Vocabulary

    meter = Vocabulary()
    meter.verify()
    return meter


def source_times(note, key, item):
    start, stop = item.word_start, item.word_stop
    return {
        "id": key,
        "speaker": item.speaker,
        "start_ms": item.start_ms,
        "end_ms": item.end_ms,
        "word_start": start,
        "word_stop": stop,
        "emphasis": [
            h["word"] - 1 for h in note["highlights"] if start < h["word"] <= stop
        ],
        "alerts": [
            a for a in note.get("alerts", ())
            if a["word_index"] is not None and start <= a["word_index"] < stop
        ],
    }


def select(note, question, vocab, *, context=1024, budget=512):
    def count(text):
        return len(vocab.ordinary(text))

    def full(text):
        return len(vocab.tokenize(render_prompt(VOICE_PERSONA, [Turn("user", text)])))

    index = NoteIndex.from_note(note, token_count=count)
    cost = select_for_turn(
        index, question, rendered_count=full, context_tokens=context,
        output_reserve=RESERVED, budget=budget,
    )
    excerpt = cost.block
    if "<|" in excerpt.content:
        raise ValueError("Unescaped role marker")
    return {
        "status": excerpt.status, "content": excerpt.content,
        "content_tokens": excerpt.tokens, "prompt_tokens": cost.prompt_tokens,
        "context": context, "reserved": RESERVED, "lexical_overlap": excerpt.confidence,
        "sources": [
            source_times(note, key, item)
            for key, item in zip(excerpt.ids, excerpt.sources, strict=True)
        ],
    }

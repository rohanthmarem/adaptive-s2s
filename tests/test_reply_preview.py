from inkling_duplex.engine import Settings, generate_reply
from inkling_duplex.llm import Turn


class Pieces:
    def stream(self, prompt, stats):
        yield from ["That works", ".", " I", " can help."]


def test_preview_is_discardable_and_never_counts_as_confirmed():
    confirmed, guesses = [], []
    generate_reply(
        Pieces(), Settings(), [Turn("user", "hello")],
        lambda text, elapsed: confirmed.append(text), on_preview=guesses.append,
    )
    assert confirmed == ["That works.", "I can help."]
    assert "That works." in guesses
    assert guesses[guesses.index("That works.") + 1] is None

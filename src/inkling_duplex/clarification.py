import json
import re
import unicodedata

from .context_window import WindowedInkling
from .llm import END, TEXT, USER

REPEAT_REQUEST = "Could you say that another way so I can make sure I heard you right?"


def unclear_request(prompt: str) -> bool:
    _, marker, current = prompt.rpartition(USER + TEXT)
    if not marker:
        return False
    value = current.partition(END)[0]
    sentences = []
    for part in value.splitlines():
        if part.startswith('"'):
            try:
                part, _ = json.JSONDecoder().raw_decode(part)
            except ValueError:
                pass
        sentences.append(part)
    plain = unicodedata.normalize("NFKD", " ".join(sentences).casefold())
    words = re.findall(r"[^\W\d_]+", "".join(c for c in plain if not unicodedata.combining(c)))
    return any(
        words[i] in ("hang", "hange")
        and words[i - 1] in ("a", "the")
        and (i + 1 == len(words) or words[i + 1] != "of")
        for i in range(1, len(words))
    )


class CallInkling(WindowedInkling):
    def stream(self, prompt, stats=None, special=False, *, cache_prompt=True):
        if not special and unclear_request(prompt):
            return iter((REPEAT_REQUEST,))
        return super().stream(prompt, stats, special, cache_prompt=cache_prompt)

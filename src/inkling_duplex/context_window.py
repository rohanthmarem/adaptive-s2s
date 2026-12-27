from collections.abc import Callable

from .llm import END, TEXT, USER, Inkling


def fit_window(prompt: str, budget: int, token_count: Callable[[str], int]) -> str:
    if len(prompt.encode()) <= budget or token_count(prompt) <= budget:
        return prompt
    boundary = END + USER + TEXT
    header, *turns = prompt.split(boundary)
    if len(turns) < 2:
        raise ValueError("A single turn exceeds the decoder context")

    def suffix(start):
        return header + boundary + boundary.join(turns[start:])

    left, right = 1, len(turns) - 1
    if token_count(suffix(right)) > budget:
        raise ValueError("A single turn exceeds the decoder context")
    while left < right:
        mid = (left + right) // 2
        if token_count(suffix(mid)) <= budget:
            right = mid
        else:
            left = mid + 1
    return suffix(left)


class WindowedInkling(Inkling):
    def __init__(self, *, context: int, max_tokens: int, **kwargs):
        prefill = 1 if kwargs.get("append_prefill") else 5
        self.budget = context - max(max_tokens, prefill) - 2
        if self.budget <= 0 or max_tokens <= 0:
            raise ValueError("Invalid context size or output reservation")
        super().__init__(max_tokens=max_tokens, **kwargs)

    def _bounded(self, prompt: str) -> str:
        return fit_window(prompt, self.budget, lambda text: len(self.tokenize(text)))

    def prime_prefix(self, text: str) -> int:
        return super().prime_prefix(self._bounded(text))

    def stream(self, prompt, stats=None, special=False, *, cache_prompt=True):
        return super().stream(self._bounded(prompt), stats, special, cache_prompt=cache_prompt)

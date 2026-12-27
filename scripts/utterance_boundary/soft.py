from inkling_duplex.phrases import (
    CLAUSE_END, MARKUP, SENTENCE_END, WORD_END, PhraseSplitter as Current, plain_typography,
)
from scripts.utterance_boundary.candidate import EXTENSION, balance, boundary


class SoftGuard(Current):
    def _cut(self, text):
        original = super()._cut(text)
        if self.emitted or original <= 0:
            return original
        if any(m.end() == original for m in SENTENCE_END.finditer(text, 0, original)):
            return original
        plain = plain_typography(text)
        cap = self.first_max_words
        stack = []
        previous = ""
        limit = 0
        for count, match in enumerate(WORD_END.finditer(plain), 1):
            prior, previous = previous, MARKUP.sub("", match[0].rstrip())
            balance(previous.replace("'", ""), stack)
            if match.end() < original:
                continue
            if match.end() == original:
                limit = count + EXTENSION
            is_clause = count >= self.first_min_words and CLAUSE_END.search(match[0])
            if is_clause or cap > 0 and count >= cap:
                allowed = not stack and boundary(prior, previous, plain[match.end():].lstrip())
                if allowed:
                    return match.end()
                if allowed is None and count < limit:
                    return -1
            if count >= limit:
                return original
        return -1

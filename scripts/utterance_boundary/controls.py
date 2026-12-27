from inkling_duplex.phrases import AMBIGUOUS_END, CLAUSE_END, SENTENCE_END, WORD_END, PhraseSplitter, speakable
from scripts.utterance_boundary.candidate import PhraseSplitter as Candidate


class EndOnly(PhraseSplitter):
    def _cut(self, text):
        return -1

    def preview(self):
        return None


class OneLater(PhraseSplitter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending = []

    def feed(self, piece):
        previous, self.pending = self.pending, super().feed(piece)
        return previous

    def preview(self):
        return None

    def flush(self):
        previous, self.pending = self.pending, []
        return previous + super().flush()


class Veto(PhraseSplitter):
    def _cut(self, text):
        first = not self.emitted
        floor = self.first_min_words if first else self.min_words
        rules = [(SENTENCE_END, min(floor, 2))]
        if first:
            rules.append((CLAUSE_END, floor))
            if self.first_max_words:
                rules.append((WORD_END, self.first_max_words))
        for pattern, minimum in rules:
            for match in pattern.finditer(text):
                prefix = speakable(text[:match.end()])
                if (len(prefix.split()) >= minimum and not AMBIGUOUS_END.search(prefix)
                        and prefix.count('"') % 2 == 0):
                    return match.end()
        return -1


SYSTEMS = {"current": PhraseSplitter, "end_only": EndOnly, "one_later": OneLater, "veto": Veto, "candidate": Candidate}

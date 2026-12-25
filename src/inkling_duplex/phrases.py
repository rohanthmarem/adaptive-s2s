import re

SENTENCE_END = re.compile(r"[.!?…]+[\"')\]]*\s")
CLAUSE_END = re.compile(r"[,;:—–]\s")
WORD_END = re.compile(r"\S+\s")
MARKUP = re.compile(r"[*_#`>|]+")


TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def plain_typography(text: str) -> str:
    return text.translate(TYPOGRAPHY)


def speakable(text: str) -> str:
    return re.sub(r"\s+", " ", MARKUP.sub("", plain_typography(text))).strip()


class PhraseSplitter:
    def __init__(self, first_min_words: int = 2, min_words: int = 8, first_max_words: int = 0):
        self.buffer = ""
        self.emitted = 0
        self.first_min_words = first_min_words
        self.min_words = min_words
        self.first_max_words = first_max_words

    def _cut(self) -> int:
        floor = self.first_min_words if self.emitted == 0 else self.min_words
        for match in SENTENCE_END.finditer(self.buffer):
            if len(self.buffer[: match.end()].split()) >= min(floor, 2):
                return match.end()
        if self.emitted == 0:
            for match in CLAUSE_END.finditer(self.buffer):
                if len(self.buffer[: match.end()].split()) >= floor:
                    return match.end()
            if self.first_max_words:
                return self._word_cut(self.first_max_words)
        return -1

    def _word_cut(self, words: int) -> int:
        boundaries = [m.end() for m in WORD_END.finditer(self.buffer)]
        return boundaries[words - 1] if len(boundaries) >= words else -1

    def feed(self, piece: str) -> list[str]:
        self.buffer += piece
        out = []
        while (cut := self._cut()) > 0:
            phrase = speakable(self.buffer[:cut])
            self.buffer = self.buffer[cut:]
            if phrase:
                out.append(phrase)
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        phrase = speakable(self.buffer)
        self.buffer = ""
        if phrase:
            self.emitted += 1
            return [phrase]
        return []

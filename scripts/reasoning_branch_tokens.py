from __future__ import annotations

import json
import struct
from hashlib import sha256
from pathlib import Path

import regex

from inkling_duplex.llm import MODEL, TEXT

ROOT = Path(__file__).resolve().parents[1]
Q2 = ROOT / "out/decode/models/Inkling-2-Mini-UD-Q2_K_XL.gguf"
HEADER_BYTES = 11979968
HEADER_SHA = "8844446bcb0013f823b8c21af7848093b6e2d517c3c4e4ee6529308a08cc23cb"
NATIVE_SHA = "3a5773d66f4e49915b21271e029ae84348c1ac847ad0050c36deb425cecbfa49"
TOKEN_SHA = {
    "0.0": "23eba9f8534adcab2b3b0b8403a775b85bb75cb472bf7e269d3ba0f613b36b5f",
    "0.2": "b0eb296b03cb8e4e56b7601980959402937c55215c61959ea9a8c92d04e8799b",
}
ORDINARY = 199998
TOTAL = 200058
MARKER = regex.compile(r"<\|[^|<>]+\|>")
LEAD = r"[^\r\n\p{L}\p{N}]?"
UPPER = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
LOWER = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
ENDINGS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
WORDS = regex.compile(
    rf"{LEAD}{UPPER}*{LOWER}+{ENDINGS}|{LEAD}{UPPER}+{LOWER}*{ENDINGS}"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def read_vocabulary(source):
    header = source.read(HEADER_BYTES)
    if len(header) != HEADER_BYTES or sha256(header).hexdigest() != HEADER_SHA:
        raise ValueError("Unexpected Q2 metadata header")
    key = b"tokenizer.ggml.tokens"
    field = struct.pack("<Q", len(key)) + key + struct.pack("<IIQ", 9, 8, TOTAL)
    offset = header.index(field) + len(field)
    visible = {*range(33, 127), *range(161, 173), *range(174, 256)}
    inverse = {256 + i: byte for i, byte in enumerate(sorted(set(range(256)) - visible))}
    tokens = []
    for i in range(TOTAL):
        size = struct.unpack_from("<Q", header, offset)[0]
        offset += 8
        raw = header[offset : offset + size]
        token = raw.decode().translate(inverse).encode("latin-1") if i < ORDINARY else raw
        tokens.append(token)
        offset += size
    return tokens


def combine(data: bytes, ranks: dict[bytes, int]):
    if data in ranks:
        return [ranks[data]]
    if len(data) > 512:
        raise ValueError("Unsupported pretoken length")
    parts = [data[i : i + 1] for i in range(len(data))]
    while len(parts) > 1:
        best, at = ORDINARY, -1
        for i in range(len(parts) - 1):
            rank = ranks.get(parts[i] + parts[i + 1], ORDINARY)
            if rank < best:
                best, at = rank, i
        if at < 0:
            break
        parts[at] += parts.pop(at + 1)
    return [ranks[part] for part in parts]


class Vocabulary:
    def __init__(self):
        with Q2.open("rb", buffering=0) as source:
            self.table = read_vocabulary(source)
            if source.tell() != HEADER_BYTES:
                raise ValueError("Read beyond tokenizer metadata")
        self.ranks = {self.table[i]: i for i in range(ORDINARY)}
        self.special = {self.table[i].decode(): i for i in range(ORDINARY, TOTAL)}
        if len(self.ranks) != ORDINARY or len(self.special) != TOTAL - ORDINARY:
            raise ValueError("Duplicate vocabulary entries")

    def ordinary(self, text: str):
        result = []
        end = 0
        for word in WORDS.finditer(text):
            if word.start() != end:
                raise ValueError("Pretokenizer skipped an input character")
            result.extend(combine(word[0].encode(), self.ranks))
            end = word.end()
        if end != len(text):
            raise ValueError("Unconsumed input")
        return result

    def tokenize(self, text: str):
        result = []
        start = 0
        for marker in MARKER.finditer(text):
            if marker[0] not in self.special:
                continue
            result.extend(self.ordinary(text[start : marker.start()]))
            result.append(self.special[marker[0]])
            start = marker.end()
        result.extend(self.ordinary(text[start:]))
        return result

    def decode(self, ids):
        return b"".join(self.table[token] for token in ids).decode()

    def verify(self):
        data = (ROOT / "experiments/decode/native/protocol.json").read_bytes()
        if sha256(data).hexdigest() != NATIVE_SHA:
            raise ValueError("The published renderer fixtures changed")
        reference = json.loads(data)
        if len(reference["questions"]) != 100 or reference["renderer"] != "0.5.2":
            raise ValueError("Wrong renderer panel")
        for effort, expected in TOKEN_SHA.items():
            prefix = reference["prefixes"][effort]
            ids = self.tokenize(prefix["text"])
            if ids != prefix["ids"]:
                raise ValueError("Prefix differs from TML")
            panel = []
            for question in reference["questions"].values():
                suffix = self.decode(question["suffix_ids"])
                text = prefix["text"] + suffix
                if (
                    effort == "0.0"
                    and sha256((text + MODEL + TEXT).encode()).hexdigest() != question["direct_prompt_sha256"]
                ):
                    raise ValueError("Decoded text differs from the published direct prompt")
                tokens = self.tokenize(text)
                if tokens != ids + question["suffix_ids"]:
                    raise ValueError("Token IDs differ from the TML renderer")
                panel.append(tokens)
            if sha256(json.dumps(panel).encode()).hexdigest() != expected:
                raise ValueError("Mismatched TML panel digest")
        return {
            "source": str(Q2.relative_to(ROOT)),
            "bytes_read": HEADER_BYTES,
            "metadata_sha256": HEADER_SHA,
            "vocab": len(self.table),
            "reference": "experiments/decode/native/protocol.json",
            "reference_sha256": NATIVE_SHA,
            "reference_tml_version": reference["renderer"],
            "direct_text_hash_matches": len(reference["questions"]),
            "full_id_matches": len(reference["questions"]) * len(TOKEN_SHA),
            "token_ids_sha256": TOKEN_SHA,
            "pretokenizer": "https://github.com/ggml-org/llama.cpp/blob/b13718/src/llama-vocab.cpp",
            "unicode_pattern": "https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py",
            "regex_version": regex.__version__,
        }

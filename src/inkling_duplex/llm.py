import json
import time
from dataclasses import dataclass, field
from typing import Iterator

import httpx

SYSTEM = "<|message_system|>"
USER = "<|message_user|>"
MODEL = "<|message_model|>"
TEXT = "<|content_text|>"
THINKING = "<|content_thinking|>"
END = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"

RANKING_GUIDANCE = (
    " Treat trailing delivery tags as hints only when evidence=good. "
    "For urgency=high give the useful answer first and keep it brief. "
    "For hesitation=high leave room for uncertainty and ask one short question only if needed. "
    "Respect explicit instructions and never read the tags aloud."
)

VOICE_PERSONA = (
    "You are a friendly voice assistant talking with someone out loud. "
    "Reply the way a sharp, warm person would speak: short, natural sentences, no lists, no markdown, "
    "no emojis, no stage directions. Usually one to three sentences. "
    "If the user interrupts you, drop what you were saying and respond to what they just said."
)


@dataclass
class Turn:
    role: str
    text: str
    cue_suffix: str = ""

    @property
    def rendered_text(self) -> str:
        if self.role == "user" and self.cue_suffix:
            return self.cue_suffix
        return self.text


class ThinkingStripper:
    """Streaming guard that strips <|content_thinking|>...<|content_text|> blocks before TTS."""

    def __init__(self):
        self._buf = ""
        self._in_thinking = False

    def feed(self, piece: str) -> str:
        if not piece:
            return ""
        self._buf += piece
        out: list[str] = []
        while self._buf:
            if self._in_thinking:
                idx = self._buf.find(TEXT)
                if idx != -1:
                    self._buf = self._buf[idx + len(TEXT) :]
                    self._in_thinking = False
                    continue
                # Hold possible partial suffix of TEXT tag
                keep = len(TEXT) - 1
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]
                break
            idx = self._buf.find(THINKING)
            if idx != -1:
                if idx > 0:
                    out.append(self._buf[:idx])
                self._buf = self._buf[idx + len(THINKING) :]
                self._in_thinking = True
                continue
            # Also strip stray TEXT/END control markers if echoed
            if TEXT in self._buf:
                self._buf = self._buf.replace(TEXT, "")
                continue
            # Keep tail only if it could be the start of a control tag "<|"
            lt = self._buf.rfind("<")
            if lt != -1 and len(self._buf) - lt < len(THINKING):
                if lt > 0:
                    out.append(self._buf[:lt])
                    self._buf = self._buf[lt:]
                break
            out.append(self._buf)
            self._buf = ""
        return "".join(out)

    def flush(self) -> str:
        if self._in_thinking:
            self._buf = ""
            return ""
        rem = self._buf.replace(TEXT, "").replace(THINKING, "")
        self._buf = ""
        return rem


def render_header(system: str, effort: float = 0.0) -> str:
    return f"{SYSTEM}{TEXT}{system}{END}{SYSTEM}{TEXT}Thinking effort level: {effort:g}{END}"


def render_prompt(system: str, turns: list[Turn], effort: float = 0.0, think: bool = False) -> str:
    if turns and turns[-1].role == "user" and any(
        tag in turns[-1].cue_suffix.rsplit('"', 1)[-1].split() for tag in ("hesitation=high", "urgency=high")
    ) and RANKING_GUIDANCE not in system:
        system += RANKING_GUIDANCE
    header = render_header(system, effort)
    body = "".join(f"{USER if t.role == 'user' else MODEL}{TEXT}{t.rendered_text}{END}" for t in turns)
    opener = MODEL if think else f"{MODEL}{TEXT}"
    return header + body + opener


def stable_prefix(partial: str) -> str:
    words = partial.split()
    return " ".join(words[:-1]) if len(words) > 1 else ""


@dataclass
class StreamStats:
    first_token_s: float = 0.0
    total_s: float = 0.0
    tokens: int = 0
    token_times: list[float] = field(default_factory=list)
    server_timings: dict[str, float] = field(default_factory=dict)


class Inkling:
    def __init__(
        self,
        url: str = "http://127.0.0.1:8091",
        max_tokens: int = 160,
        temperature: float = 0.6,
        slot: int = 0,
        lora: list[dict] | None = None,
        ban_thinking: bool = True,
        *,
        append_prefill: bool = False,
    ):
        self.url = url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.slot = slot
        self.lora = lora
        self.ban_thinking = ban_thinking
        self.append_prefill = append_prefill
        self.client = httpx.Client(timeout=120)
        self._thinking_token_id: int | None = None
        self._stop_ids: set[int] | None = None

    def _thinking_id(self) -> int | None:
        if not self.ban_thinking:
            return None
        if self._thinking_token_id is None:
            try:
                toks = self.tokenize(THINKING)
                self._thinking_token_id = toks[0] if len(toks) == 1 else -1
            except Exception:
                self._thinking_token_id = -1
        return self._thinking_token_id if self._thinking_token_id and self._thinking_token_id >= 0 else None

    def _stop_token_ids(self) -> set[int]:
        if self._stop_ids is None:
            ids: set[int] = set()
            for marker in (END_SAMPLING, END, USER, MODEL):
                try:
                    toks = self.tokenize(marker)
                    if len(toks) == 1:
                        ids.add(int(toks[0]))
                except Exception:
                    pass
            self._stop_ids = ids
        return self._stop_ids

    def stream(
        self, prompt: str, stats: StreamStats | None = None, special: bool = False, *, cache_prompt: bool = True
    ) -> Iterator[str]:
        stop_markers = (END_SAMPLING, END, USER, MODEL)
        stop_ids = set() if special else self._stop_token_ids()
        body: dict = {
            "prompt": prompt,
            "id_slot": self.slot,
            "stream": True,
            "n_predict": self.max_tokens,
            "cache_prompt": cache_prompt,
            "temperature": self.temperature,
            "top_p": 0.95,
            "stop": [] if special else list(stop_markers),
        }
        if self.lora is not None:
            body["lora"] = self.lora
        tid = self._thinking_id()
        if tid is not None and not special:
            body["logit_bias"] = [[tid, False]]
        started = time.perf_counter()
        with self.client.stream("POST", f"{self.url}/completion", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                chunk = json.loads(line[6:])
                if stats is not None and chunk.get("timings"):
                    stats.server_timings.update(chunk["timings"])
                chunk_tokens = chunk.get("tokens") or ()
                if not special and stop_ids and any(int(t) in stop_ids for t in chunk_tokens):
                    break
                piece = chunk.get("content", "")
                if piece:
                    if not special:
                        hit_stop = False
                        for marker in stop_markers:
                            if marker in piece:
                                piece = piece.split(marker, 1)[0]
                                hit_stop = True
                                break
                        if piece:
                            now = time.perf_counter() - started
                            if stats is not None:
                                if stats.tokens == 0:
                                    stats.first_token_s = now
                                stats.tokens += 1
                                stats.token_times.append(now)
                            yield piece
                        if hit_stop:
                            break
                    else:
                        now = time.perf_counter() - started
                        if stats is not None:
                            if stats.tokens == 0:
                                stats.first_token_s = now
                            stats.tokens += 1
                            stats.token_times.append(now)
                        yield piece
                if chunk.get("stop"):
                    break
        if stats is not None:
            stats.total_s = time.perf_counter() - started

    def set_lora(self, adapters: list[dict]) -> None:
        """Apply or disable loaded GGUF LoRA adapters on llama-server via POST /lora-adapters."""
        self.lora = adapters
        r = self.client.post(f"{self.url}/lora-adapters", json=adapters)
        r.raise_for_status()

    def tokenize(self, text: str) -> list[int]:
        response = self.client.post(f"{self.url}/tokenize", json={"content": text, "add_special": False, "parse_special": True})
        response.raise_for_status()
        return response.json()["tokens"]

    def prime(self, system: str, effort: float = 0.0, turns: list[Turn] | None = None, partial_user: str = "") -> int:
        if self.append_prefill and partial_user:
            return 0
        history = "".join(f"{USER if t.role == 'user' else MODEL}{TEXT}{t.rendered_text}{END}" for t in turns or [])
        partial = stable_prefix(partial_user)
        if partial and RANKING_GUIDANCE in system:
            partial = json.dumps(partial, ensure_ascii=False)[:-1]
        return self.prime_prefix(render_header(system, effort) + history + USER + TEXT + partial)

    def prime_prefix(self, text: str) -> int:
        prefix = self.tokenize(text)
        filler = [] if self.append_prefill else self.tokenize(" so so so so")[:4]
        body: dict = {"prompt": prefix + filler, "id_slot": self.slot, "n_predict": 1, "cache_prompt": True}
        if self.lora is not None:
            body["lora"] = self.lora
        response = self.client.post(f"{self.url}/completion", json=body)
        response.raise_for_status()
        return len(prefix)

    def complete(self, prompt: str) -> str:
        stripper = ThinkingStripper()
        parts = [stripper.feed(piece) for piece in self.stream(prompt)]
        parts.append(stripper.flush())
        return "".join(parts).strip()


class TinkerInkling:
    """Drop-in Inkling client backed by Tinker's hosted GPU sampling API (free tier supported)."""

    DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    STOP_TOKEN_IDS = (200006, 200010, 200000, 200001)

    def __init__(
        self,
        model_path: str | None = None,
        base_model: str = DEFAULT_MODEL,
        max_tokens: int = 96,
        temperature: float = 0.0,
        api_key: str | None = None,
        client=None,
        tokenizer=None,
    ):
        self.model_path = model_path
        self.base_model = base_model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._api_key = api_key
        self._client = client
        self._tok = tokenizer

    def _ensure_tokenizer(self):
        if self._tok is None:
            from tml_renderers import renderers

            self._tok = renderers.Inkling2(effort=0.0).tokenizer
        return self._tok

    def _ensure_client(self):
        if self._client is None:
            import os
            import tinker

            if self._api_key and not os.environ.get("TINKER_API_KEY"):
                os.environ["TINKER_API_KEY"] = self._api_key
            sc = tinker.ServiceClient()
            if self.model_path:
                self._client = sc.create_sampling_client(model_path=self.model_path)
            else:
                self._client = sc.create_sampling_client(base_model=self.base_model)
            if hasattr(self._client, "result"):
                self._client = self._client.result()
        return self._client

    def tokenize(self, text: str) -> list[int]:
        import re

        tok = self._ensure_tokenizer()
        if hasattr(tok, "encode_special") and hasattr(tok, "encode_ordinary"):
            names = set(tok.special_tokens() if callable(tok.special_tokens) else tok.special_tokens)
            ids: list[int] = []
            start = 0
            for marker in re.finditer(r"<\|([^|<>]+)\|>", text):
                name = marker[1] if marker[1] in names else marker[0]
                if name not in names:
                    continue
                if start < marker.start():
                    ids.extend(tok.encode_ordinary(text[start : marker.start()]))
                ids.append(int(tok.encode_special(name)))
                start = marker.end()
            if start < len(text):
                ids.extend(tok.encode_ordinary(text[start:]))
            return ids
        return list(tok.encode(text, allowed_special="all"))

    def prime(self, system: str, effort: float = 0.0, turns: list[Turn] | None = None, partial_user: str = "") -> int:
        self._ensure_client()
        return 0

    def stream(self, prompt: str, stats: StreamStats | None = None, special: bool = False) -> Iterator[str]:
        from tinker import types

        tok = self._ensure_tokenizer()
        client = self._ensure_client()
        started = time.perf_counter()
        prompt_ids = self.tokenize(prompt)
        stop_ids = [] if special else list(self.STOP_TOKEN_IDS)
        res = client.sample(
            prompt=types.ModelInput.from_ints(prompt_ids),
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                stop=stop_ids,
            ),
        ).result()
        seq_tokens = list(res.sequences[0].tokens)
        if not special:
            clean_tokens: list[int] = []
            stop_set = set(self.STOP_TOKEN_IDS)
            is_sp = getattr(tok, "is_special_token", None)
            for tid in seq_tokens:
                it = int(tid)
                if it in stop_set or (callable(is_sp) and is_sp(it)):
                    break
                clean_tokens.append(it)
            seq_tokens = clean_tokens
        text = tok.decode(seq_tokens)
        if not special:
            for marker in (END_SAMPLING, END, USER, MODEL, "<|"):
                if marker in text:
                    text = text.split(marker, 1)[0]
        now = time.perf_counter() - started
        if stats is not None:
            stats.first_token_s = now
            stats.total_s = now
            stats.tokens = len(seq_tokens)
            stats.token_times.append(now)
        if text:
            yield text

    def complete(self, prompt: str) -> str:
        stripper = ThinkingStripper()
        parts = [stripper.feed(piece) for piece in self.stream(prompt)]
        parts.append(stripper.flush())
        return "".join(parts).strip()

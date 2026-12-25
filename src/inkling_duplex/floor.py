import math
from dataclasses import dataclass

import httpx

from .llm import END, MODEL, SYSTEM, TEXT, USER, Turn

RESPOND, LISTEN, ACKNOWLEDGE = "respond", "listen", "mm-hmm"
YIELD, KEEP = "yield", "keep"
WHILE_SILENT = (RESPOND, LISTEN, ACKNOWLEDGE)
WHILE_TALKING = (YIELD, KEEP)

CONTROLLER = (
    "You decide the turn-taking of a voice assistant in a live spoken conversation, moment by moment. "
    "Each message shows the conversation so far and what is happening in the audio right now, and lists the allowed actions.\n"
    "When the assistant is silent:\n"
    "respond: the user's last sentence is complete and they have gone quiet. Statements count: if someone tells you something complete, you answer it. Longer silence makes respond more likely.\n"
    "listen: the user's words are clearly unfinished: they trail off on a word like and, or, but, so, like, maybe, the, a, or a filler like um, or the idea is cut mid-way.\n"
    "mm-hmm: the user is in the middle of telling a longer story and has just finished a clause, so a short acknowledgement fits while they carry on.\n"
    "When the assistant is talking:\n"
    "yield: the user is really taking the floor (a question, correction, objection or new topic).\n"
    "keep: the user only made a backchannel like mm-hmm, yeah or right, or agreed.\n"
    "Examples:\n"
    "User: \"I just got back from Lisbon and honestly the food was\" silence 0.6 s -> listen\n"
    "User: \"I just got back from Lisbon and the food was amazing.\" silence 0.6 s -> respond\n"
    "User: \"So my sister called me last week, and she was telling me about her new job,\" silence 0.4 s -> mm-hmm\n"
    "User: \"What time does the pharmacy close\" silence 0.6 s -> respond\n"
    "User: \"I'm looking for a laptop for, um,\" silence 0.8 s -> listen\n"
    "Assistant talking, user says \"Yeah.\" -> keep\n"
    "Assistant talking, user says \"Wait, what about the price?\" -> yield\n"
    "Answer with one allowed action only."
)
LIVE_OPENER = "Conversation so far:"
MISSING_LOGPROB = -30.0


def render_header() -> str:
    return f"{SYSTEM}{TEXT}{CONTROLLER}{END}{SYSTEM}{TEXT}Thinking effort level: 0{END}"


def render_conversation(history: list[Turn]) -> str:
    return "\n".join(f"{'User' if t.role == 'user' else 'Assistant'}: {t.text}" for t in history) or "(nothing yet)"


def render_now(heard: str, agent_active: bool, agent_said: str, silence: float, cue_summary: str = "") -> str:
    extra = f"\nDelivery cue: {cue_summary}" if cue_summary else ""
    if agent_active:
        return f"The assistant is talking and has said: \"{agent_said}\"\nThe user just said over it: \"{heard}\"{extra}\nAllowed: yield, keep."
    return f"The user has said: \"{heard}\"{extra}\nSilence since then: {silence:.1f} s.\nAllowed: respond, listen, mm-hmm."


def render_floor_prompt(
    history: list[Turn],
    heard: str,
    agent_active: bool,
    agent_said: str,
    silence: float,
    cue_summary: str = "",
) -> str:
    live = f"{LIVE_OPENER}\n{render_conversation(history)}\n\nRight now:\n{render_now(heard, agent_active, agent_said, silence, cue_summary)}"
    return f"{render_header()}{USER}{TEXT}{live}{END}{MODEL}{TEXT}"


def normalize(logprobs: dict[str, float]) -> dict[str, float]:
    peak = max(logprobs.values())
    weights = {k: math.exp(v - peak) for k, v in logprobs.items()}
    total = sum(weights.values())
    return {k: w / total for k, w in weights.items()}


@dataclass
class Decision:
    action: str
    probs: dict[str, float]


class FloorController:
    def __init__(
        self,
        url: str = "http://127.0.0.1:8091",
        slot: int = 1,
        respond_threshold: float = 0.5,
        top_n: int = 40,
        disable_lora: bool = True,
    ):
        self.url = url.rstrip("/")
        self.slot = slot
        self.respond_threshold = respond_threshold
        self.top_n = top_n
        self.disable_lora = disable_lora
        self.client = httpx.Client(timeout=60)
        self.first_ids = {a: self._first_token(a) for a in WHILE_SILENT + WHILE_TALKING}

    def _tokenize(self, text: str, special: bool = False) -> list[int]:
        response = self.client.post(f"{self.url}/tokenize", json={"content": text, "add_special": False, "parse_special": special})
        response.raise_for_status()
        return response.json()["tokens"]

    def _first_token(self, word: str) -> int:
        return self._tokenize(word)[0]

    def prime(self, history: list[Turn] | None = None):
        prefix = render_header() + USER + TEXT + LIVE_OPENER + "\n" + (render_conversation(history) if history else "")
        tokens = self._tokenize(prefix, special=True) + self._tokenize(" so so so so")[:4]
        body: dict = {"prompt": tokens, "id_slot": self.slot, "n_predict": 1, "cache_prompt": True}
        if self.disable_lora:
            body["lora"] = []
        self.client.post(f"{self.url}/completion", json=body).raise_for_status()

    def probabilities(
        self,
        history: list[Turn],
        heard: str,
        agent_active: bool,
        agent_said: str = "",
        silence: float = 0.0,
        cue_summary: str = "",
    ) -> dict[str, float]:
        prompt = render_floor_prompt(history, heard, agent_active, agent_said, silence, cue_summary=cue_summary)
        body: dict = {
            "prompt": prompt,
            "id_slot": self.slot,
            "n_predict": 1,
            "n_probs": self.top_n,
            "temperature": 0,
            "cache_prompt": True,
        }
        if self.disable_lora:
            body["lora"] = []
        response = self.client.post(f"{self.url}/completion", json=body)
        response.raise_for_status()
        top = {p["id"]: p["logprob"] for p in response.json()["completion_probabilities"][0]["top_logprobs"]}
        options = WHILE_TALKING if agent_active else WHILE_SILENT
        return normalize({a: top.get(self.first_ids[a], MISSING_LOGPROB) for a in options})

    def decide(
        self,
        history: list[Turn],
        heard: str,
        agent_active: bool,
        agent_said: str = "",
        silence: float = 0.0,
        cue_summary: str = "",
    ) -> Decision:
        probs = self.probabilities(history, heard, agent_active, agent_said, silence, cue_summary=cue_summary)
        if agent_active:
            return Decision(max(probs, key=probs.get), probs)
        if probs[RESPOND] >= self.respond_threshold:
            return Decision(RESPOND, probs)
        return Decision(LISTEN if probs[LISTEN] >= probs[ACKNOWLEDGE] else ACKNOWLEDGE, probs)

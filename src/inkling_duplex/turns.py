import math
import re
from dataclasses import dataclass
from typing import Callable

BACKCHANNEL_WORDS = {
    "mm", "mmm", "hmm", "mhm", "uh-huh", "uh", "huh", "um", "yeah", "yep", "yes", "ok", "okay", "right",
    "sure", "wow", "oh", "ah", "i", "see", "got", "it", "cool", "nice", "really", "true", "totally",
    "exactly", "alright", "gotcha", "mm-hmm", "mhmm", "uh-uh",
}


def word_list(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:[-'][a-z]+)*", text.lower())


def is_backchannel(text: str) -> bool:
    words = word_list(text)
    return 0 < len(words) <= 3 and all(w in BACKCHANNEL_WORDS for w in words)


def is_echo(heard: str, agent_text: str, overlap: float = 0.7) -> bool:
    words = word_list(heard)
    if not words or not agent_text:
        return False
    spoken = set(word_list(agent_text))
    return sum(w in spoken for w in words) / len(words) >= overlap


@dataclass
class TurnSettings:
    vad_on: float = 0.5
    vad_off: float = 0.35
    prefix_s: float = 0.3
    min_voiced_s: float = 0.12
    end_silence_s: float = 0.2
    turn_threshold: float = 0.5
    turn_check_every_s: float = 0.1
    max_silence_s: float = 3.0
    barge_in_s: float = 0.35
    barge_recheck_s: float = 0.3
    backchannel: bool = False
    backchannel_pause_s: float = 0.3
    backchannel_max_turn_prob: float = 0.2
    backchannel_every_s: float = 4.0
    backchannel_min_voiced_s: float = 1.5
    statement_silence_s: float = 0.0
    question_silence_s: float = 0.0
    speculate: bool = True
    barge_patience_s: float = -1.0
    barge_min_agent_s: float = 1.5
    partial_every_s: float = 0.0
    floor: str = "rules"
    floor_recheck_s: float = 0.5
    floor_min_silence_s: float = 0.0


@dataclass
class Event:
    kind: str
    t: float
    start: float = 0.0
    end: float = 0.0
    text: str = ""
    turn_prob: float | None = 0.0


class TurnTaker:
    def __init__(
        self,
        settings: TurnSettings,
        hear: Callable[[float, float], str],
        turn_probability: Callable[[float, float], float],
        echo_of: Callable[[], str] = lambda: "",
        floor: Callable | None = None,
        deadline: Callable[[float, float], float | None] | None = None,
    ):
        self.s = settings
        self.hear = hear
        self.turn_probability = turn_probability
        self.echo_of = echo_of
        if deadline is not None and floor is not None:
            raise ValueError("A learned endpoint cannot override the floor controller")
        self.deadline = deadline
        self.floor = floor
        self.turn_open = False
        self.turn_start = 0.0
        self.last_voice = 0.0
        self.voiced = 0.0
        self.last_turn_check = -1.0
        self.barge_checked_at = -1.0
        self.overlap_only = False
        self.agent_was_active = False
        self.last_backchannel = -10.0
        self.heard_text = ""
        self.heard_until = -1.0
        self.candidate_for = -1.0
        self.partial_at = 0.0
        self.real_interruption = False

    def step(self, t: float, prob: float, frame_s: float, agent_active: bool, agent_elapsed: float = 0.0) -> list[Event]:
        s = self.s
        speaking = prob >= s.vad_on or (self.turn_open and prob >= s.vad_off and t - self.last_voice <= frame_s * 1.5)
        if speaking:
            return self._voiced(t, frame_s, agent_active, agent_elapsed)
        if not self.turn_open:
            return []
        silence = round(t - self.last_voice, 9)
        if self.voiced < s.min_voiced_s and silence > s.end_silence_s:
            self.turn_open = False
            return []
        if silence < s.end_silence_s:
            return []
        if self.floor is not None:
            return self._floor_step(t, silence, agent_active)
        if self.deadline is not None:
            release = self.deadline(self.last_voice, t)
            if release is not None and (not math.isfinite(release) or release < self.last_voice):
                raise ValueError("Endpoint must follow the last voiced sample")
            if silence >= s.max_silence_s or (release is not None and round(release - t, 9) <= 0):
                return self._finish(t, agent_active, None)
            return self._candidate(t, None) if release is not None else []
        if self.last_turn_check >= 0 and t - self.last_turn_check < s.turn_check_every_s:
            return []
        self.last_turn_check = t
        prob_end = self.turn_probability(self.turn_start, t)
        if prob_end < s.turn_threshold and silence < s.max_silence_s:
            if (
                s.backchannel
                and prob_end <= s.backchannel_max_turn_prob
                and silence >= s.backchannel_pause_s
                and t - self.last_backchannel >= s.backchannel_every_s
                and self.voiced >= s.backchannel_min_voiced_s
                and not agent_active
            ):
                self.last_backchannel = t
                return [Event("backchannel", t, turn_prob=prob_end)]
            return []
        if self.real_interruption and s.barge_patience_s >= 0:
            waiting = silence < s.barge_patience_s
        else:
            patience = max(s.statement_silence_s, s.question_silence_s)
            waiting = silence < patience and silence < s.max_silence_s and (silence < s.question_silence_s or not self._sounds_like_question(t))
        if waiting:
            return self._candidate(t, prob_end)
        return self._finish(t, agent_active, prob_end)

    def _candidate(self, t, prob_end):
        if self.s.speculate and self.candidate_for != self.last_voice:
            self.candidate_for = self.last_voice
            return [Event("candidate", t, self.turn_start, t, turn_prob=prob_end)]
        return []

    def _finish(self, t, agent_active, prob_end):
        self.turn_open = False
        if self.overlap_only or (self.agent_was_active and agent_active):
            heard = self.hear(self.turn_start, t)
            if not heard or is_backchannel(heard) or is_echo(heard, self.echo_of()):
                return [Event("turn_ignored", t, self.turn_start, t, heard, prob_end)]
        return [Event("endpoint", t, self.turn_start, t, turn_prob=prob_end)]

    def _heard_now(self, t: float) -> str:
        if self.heard_until != self.last_voice:
            self.heard_text = self.hear(self.turn_start, t)
            self.heard_until = self.last_voice
        return self.heard_text

    def _sounds_like_question(self, t: float) -> bool:
        return self._heard_now(t).rstrip().endswith("?")

    def _floor_step(self, t: float, silence: float, agent_active: bool) -> list[Event]:
        s = self.s
        timed_out = silence >= s.max_silence_s
        if not timed_out and silence < s.floor_min_silence_s:
            return []
        if not timed_out and self.last_turn_check >= 0 and t - self.last_turn_check < s.floor_recheck_s:
            return []
        self.last_turn_check = t
        heard = self._heard_now(t)
        if self.agent_was_active and agent_active:
            self.turn_open = False
            return [Event("turn_ignored", t, self.turn_start, t, heard)]
        if not timed_out:
            if not heard:
                return []
            decision = self.floor(heard, False, silence)
            if decision.action == "mm-hmm" and s.backchannel and not agent_active and t - self.last_backchannel >= s.backchannel_every_s:
                self.last_backchannel = t
                return [Event("backchannel", t, turn_prob=decision.probs.get("respond", 0.0))]
            if decision.action != "respond":
                return []
            prob = decision.probs.get("respond", 0.0)
        else:
            prob = 0.0
        self.turn_open = False
        if self.overlap_only and (not heard or is_echo(heard, self.echo_of())):
            return [Event("turn_ignored", t, self.turn_start, t, heard, prob)]
        return [Event("endpoint", t, self.turn_start, t, turn_prob=prob)]

    def _voiced(self, t: float, frame_s: float, agent_active: bool, agent_elapsed: float = 0.0) -> list[Event]:
        s = self.s
        if not self.turn_open:
            self.turn_open = True
            self.turn_start = max(0.0, t - frame_s - s.prefix_s)
            self.voiced = 0.0
            self.last_turn_check = -1.0
            self.barge_checked_at = -1.0
            self.overlap_only = False
            self.agent_was_active = agent_active
            self.real_interruption = agent_active and agent_elapsed >= s.barge_min_agent_s
            self.partial_at = 0.0
        self.voiced += frame_s
        self.last_voice = t
        partial = []
        if s.partial_every_s > 0 and self.voiced - self.partial_at >= s.partial_every_s:
            self.partial_at = self.voiced
            partial = [Event("partial", t, self.turn_start, t)]
        due = self.barge_checked_at < 0 or self.voiced - self.barge_checked_at >= s.barge_recheck_s
        if not (agent_active and self.voiced >= s.barge_in_s and due):
            return partial
        self.barge_checked_at = self.voiced
        heard = self.hear(self.turn_start, t)
        if heard and not is_echo(heard, self.echo_of()) and self._takes_floor(heard):
            self.overlap_only = False
            return partial + [Event("barge_in", t, self.turn_start, t, heard)]
        self.overlap_only = bool(heard)
        return partial + [Event("overlap_ignored", t, self.turn_start, t, heard)]

    def _takes_floor(self, heard: str) -> bool:
        if self.floor is None:
            return not is_backchannel(heard)
        return self.floor(heard, True, 0.0).action == "yield"

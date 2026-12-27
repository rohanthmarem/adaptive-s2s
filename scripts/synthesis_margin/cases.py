from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Turn:
    voice: str
    speed: float
    phrases: tuple[str, ...]


def say(voice, speed, *phrases):
    return Turn(voice, speed, phrases)


STRATA = ("short", "statement", "multi")
DEV = (
    (
        say("af_heart", 1.0, "Six fresh peaches."),
        say("bm_george", 0.85, "The first rehearsal starts after lunch in the smaller concert hall."),
        say("bf_emma", 1.15, "Thanks for checking,", "the last envelope still needs a stamp."),
    ),
    (
        say("am_michael", 1.06, "She found both."),
        say("af_heart", 0.94, "We keep a soft blanket on the shelf right above the spare pillows."),
        say("af_heart", 1.0, "Could you check?", "I left the receipt by the sink.", "It was folded in half."),
    ),
    (
        say("bf_emma", 0.85, "Where's the switch?"),
        say("af_heart", 1.15, "Fasten the strap. The silver buckle should click into place."),
        say("am_michael", 0.94, "The weather changed", "so we'll meet inside the visitor center."),
    ),
    (
        say("bm_george", 1.15, "Check the clasp"),
        say("am_michael", 1.0, "Please tell me how many small plates you need for each table."),
        say("af_heart", 0.85, "That was rough.", "Would you rather talk about it after dinner?"),
    ),
    (
        say("af_heart", 0.94, "Don't rush."),
        say("bf_emma", 1.06, "When the bell rings, turn the handle twice and lift the top panel."),
        say("bm_george", 1.06, "There's a short wait.", "The doctor is finishing a call."),
    ),
)

HELD = (
    (
        say("af_heart", 0.85, "Please keep both."),
        say("am_michael", 1.06, "The yellow shuttle stops beside the clock tower every half hour."),
        say("bf_emma", 1.15, "Here's the catch.", "You need the original box and all three cables."),
    ),
    (
        say("am_adam", 0.94, "Ten clean forks."),
        say("af_heart", 1.0, "This path is still open, although the bridge at the far end is closed."),
        say("bm_george", 0.85, "I'm glad you asked.", "The red line is faster.", "It stops downtown."),
    ),
    (
        say("bf_emma", 1.15, "Was that clear?"),
        say("af_bella", 0.94, "Find a quiet space near the back of the room and pull up a chair."),
        say("af_heart", 1.06, "On the bright side,", "we have enough time to fix the loose hinge."),
    ),
    (
        say("bm_george", 1.0, "Half past eight."),
        say("af_heart", 1.15, "Stop at the crossing. A volunteer will show you the correct lane."),
        say("am_michael", 0.94, "The small one fits", "if you take the thick cover off first."),
    ),
    (
        say("af_bella", 1.06, "That's a relief."),
        say("bm_george", 0.85, "The photograph should include the whole page with a little space around the edges."),
        say("af_heart", 1.0, "I've checked twice.", "The soup contains milk. The bread is dairy free."),
    ),
    (
        say("am_michael", 0.85, "Close the latch"),
        say("af_heart", 1.06, "Whose initials are next to the date on the last sheet?"),
        say("am_adam", 1.15, "First, choose a color.", "Next, enter the width.", "Then select a finish."),
    ),
    (
        say("af_heart", 0.94, "Sounds about right."),
        say("bf_emma", 1.0, "The final stretch of the hike follows a narrow stream through the forest."),
        say("af_bella", 0.85, "It's been a long week.", "You can leave the laundry until the morning."),
    ),
    (
        say("bm_george", 1.15, "Which entrance?"),
        say("af_heart", 0.94, "Please set the first tray on the counter and slide the second one underneath."),
        say("am_michael", 1.06, "So far,", "we've received six requests for the workshop on Thursday."),
    ),
    (
        say("af_bella", 1.0, "Watch your step!"),
        say("am_adam", 1.15, "Pick a shelf near the window where the plant will get some light."),
        say("af_heart", 0.94, "We can split the fare.", "I'll cover the tip.", "Does that work for you?"),
    ),
    (
        say("bf_emma", 1.06, "Try the left."),
        say("af_heart", 0.85, "Bring a sweater. The air can feel quite cool once the sun goes down."),
        say("bm_george", 1.0, "Sorry for the mix up.", "The second copy should have gone to the front office."),
    ),
    (
        say("af_heart", 0.85, "No extra charge."),
        say("am_michael", 1.06, "Your sketch arrived safely in the mail with a note from the artist."),
        say("af_bella", 1.15, "Right now", "the upstairs sink is the only one that works."),
    ),
    (
        say("am_adam", 0.94, "Trust your instincts."),
        say("af_heart", 1.0, "Before you start the next chapter, write down the names of the two main characters."),
        say("bf_emma", 0.85, "The line is moving.", "We should be through the gate in a few minutes."),
    ),
)

GROUPS = {"development": DEV, "reserved": HELD}
ROUNDS = {"development": 2, "reserved": 6}
TREATMENTS = ("crop", "compensated")
CONTROLS = ("accelerate", "fused")
DEV_ARMS = (*CONTROLS, "whole", *TREATMENTS)
INTERRUPT = (
    "Before the building opens to the public you should walk through each floor, "
    "check the chairs and the signs beside the doors, and leave a fresh schedule on every desk."
)
DELAYS_MS = (5, 45, 115, 260)


@dataclass(frozen=True, slots=True)
class Block:
    repeat: int
    group: int
    arms: tuple[str, ...]
    positions: tuple[int, ...]
    cold: int


def schedule(split, selection=None):
    if split == "reserved" and selection not in TREATMENTS:
        raise ValueError("No frozen development selection")
    count = len(GROUPS[split])
    arms = DEV_ARMS if split == "development" else (*CONTROLS, selection)
    offsets = (0, 1, 4, 2, 3) if split == "development" else (0, 1, 2)
    for repeat in range(ROUNDS[split]):
        cycle, reverse = divmod(repeat, 2)
        indices = tuple((i + 5 * cycle) % count for i in range(count))
        for group in indices[::-1] if reverse else indices:
            sequence = tuple(arms[(group + i + cycle) % len(arms)] for i in offsets)
            jobs = tuple((group + cycle + i) % 3 for i in range(3))
            yield Block(repeat, group, sequence[::-1] if reverse else sequence,
                        jobs[::-1] if reverse else jobs, (group + repeat + 1) % 3)

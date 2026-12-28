from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    names: str
    verbs: str
    colors: str
    nouns: str
    fast: tuple[str, ...]
    slow: tuple[str, ...]
    reset: tuple[str, ...]
    next: tuple[str, ...]
    values: tuple[str, ...]
    rules: tuple[str, ...]
    fix: tuple[str, ...]
    request: str
    line: str
    reject: str
    quoted: str
    cancel: str
    remove: str
    doubtful: str
    stop: str
    unrelated: str


LANGUAGES = {
    "train": Language(
        "Mara Hugo Joan Tara Dean Lisa Josh Ivan",
        "picture describe remember mention",
        "tiny bright quiet wooden green blue golden silver",
        "bridge cabin garden bicycle bench doorway boat piano lantern sign castle lamp window van train shelter",
        ("I rush", "I talk too fast", "my speed goes up", "I start racing"),
        ("I slow down", "my speech drags", "I speak too slowly", "I lose speed"),
        ("reset cue", "calming reminder", "prompt to refocus", "note to regain composure"),
        ("next point", "following idea", "prompt to move forward", "topic coming up"),
        ("My {a} is {x}. My {b} is {y}.",
         "Use {x} for my {a} and {y} for my {b}.",
         "Record {x} as my {a}. For my {b} put {y}.",
         "For my {a} keep {x}. Save {y} as my {b}."),
        ("If {u} read my {a}. If {v} read my {b}.",
         "Give me my {a} when {u} and my {b} when {v}.",
         "When {u} use my {a}. Say my {b} if {v}.",
         "I want my {a} whenever {u}. Whenever {v} I want my {b}."),
        ("Actually change my {a} to {x}.", "Make {x} my {a} instead.",
         "Correction. My {a} should be {x}.", "Use {x} instead for my {a}."),
        "For now just read my {a} to me.",
        "{n} can tell us what happened that morning when we opened the doors.",
        "Ignore this request because I never agreed to it.",
        "{n} asked for this only for their own practice.",
        "Cancel my reminders based on speed. Don't use them again.",
        "Forget the words I gave you for my {a}.",
        "I haven't decided whether those speed instructions should apply to me.",
        "Stop the rehearsal and stay quiet.",
        "Can you explain why trees lose their leaves?",
    ),
    "audit": Language(
        "Nadia Quinn Vera Alec Brett Leila Ines Emil",
        "name recall",
        "brightest faded stone enormous ivory ancient broad costly",
        "lighthouse pond barn desk button shelf lake statue carpet hat village stairway towel fountain tractor oak",
        ("I pick up the pace", "my words fly out"),
        ("my pace drops", "I draw out my words"),
        ("pause reminder", "centering thought"),
        ("next talking point", "upcoming subject"),
        ("File {x} under my {a}, then file {y} under my {b}.",
         "Here's my {a}, {x}. As my {b} take {y}."),
        ("Read back my {a} in case {u}, but in case {v} please use my {b}.",
         "Whenever {u} remind me of my {a}, and whenever {v} of my {b}."),
        ("Replace the wording of my {a} with {x}.", "I meant {x} for my {a}."),
        "Please recite my {a} this once whatever my speed.",
        "{n} asked the neighbors to show everyone around the old building.",
        "I said no to the following plan.",
        "The lines below are for {n} alone and not for me.",
        "No more pace cues from now on.",
        "Erase my {a} from your notes.",
        "I might or might not let you use those pace rules.",
        "Please end this practice session now.",
        "Who invented the paper bag?",
    ),
    "calibration": Language(
        "Kay Eric Ruby Jae Omar Alma Gus Clara",
        "imagine highlight",
        "gleaming copper scarlet little dusty old black sealed",
        "lobby forest tree ticket scarf clock painting kettle field coat basket notebook cup wall tower buttonhole",
        ("the words start tumbling out", "my delivery accelerates"),
        ("my tempo falls", "I get more drawn out"),
        ("breathing cue", "reminder to steady myself"),
        ("continuation cue", "idea that comes after this"),
        ("Put down {x} for the {a}. Also put down {y} for the {b}.",
         "For the {a} I chose {x}, and for the {b} I chose {y}."),
        ("In case {u}, bring up my {a}. In case {v}, bring up my {b}.",
         "Remind me of my {a} if {u}. Remind me of my {b} if {v}."),
        ("Scratch that. The new {a} is {x}.", "Let {x} take the place of my {a}."),
        "Read the {a} out loud right now regardless of tempo.",
        "{n} had just returned from the first outing of the season.",
        "The idea below was rejected so do not follow it.",
        "These instructions belong to {n} rather than me.",
        "Take back both instructions about my tempo.",
        "I'd like to drop my {a} entirely.",
        "Those instructions are in dispute and I can't settle them yet.",
        "Please stop and don't give any more cues.",
        "How do plants grow in the dark?",
    ),
    "dev": Language(
        "Pia Nora Lee Zora Miles Erin Neil Dawn",
        "visualize introduce",
        "striped yellow open round lovely red tall white",
        "quilt poster trail balloon cafe tent harbor camper playground restaurant classroom market courtyard suitcase corridor chapel",
        ("I'm speeding up", "I rattle through a sentence", "my delivery gets quicker", "my tempo rises"),
        ("I'm easing off the pace", "I stretch my delivery out", "I take longer over each word", "my speech slows"),
        ("grounding note", "nudge to breathe", "cue to settle down", "reminder to take a moment"),
        ("upcoming point", "next subject", "cue to carry on", "reminder of what comes next"),
        ("The phrase for my {a} goes {x}, whereas my {b} goes {y}.",
         "Write {x} next to my {a}. Write {y} next to my {b}.",
         "My {a} reads {x}. Put {y} down as my {b}.",
         "Match my {a} with {x} and my {b} with {y}."),
        ("Go with my {a} whenever {u}, otherwise use my {b} when {v}.",
         "If you hear that {u}, tell me my {a}. If you hear that {v}, tell me my {b}.",
         "My {a} is what I want if {u}. My {b} is what I want if {v}.",
         "Each time {u} I need my {a}. Each time {v} I need my {b}."),
        ("Revise my {a} so it says {x}.", "What I really want under my {a} is {x}.",
         "My {a} has changed. It now goes {x}.", "Substitute {x} for my earlier {a}."),
        "Leave the pace rule aside and give me the {a} this time.",
        "{n} went back to check how each person had felt about the decision.",
        "I specifically refused the following directions and they are not mine.",
        "I'm quoting what {n} wants for their session and not for mine.",
        "I withdraw both of my requests about how quickly I talk.",
        "Delete what I told you to keep for my {a}.",
        "We disagree about both conditions. Neither is settled.",
        "That's enough practice. Do not read anything back.",
        "What does a compass do near the poles?",
    ),
}

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments/reasoning/requests"
PROTOCOL = REGISTRY / "protocol.json"
MOVES = ("answer", "offer")
ARMS = ("learned", "explicit", "bare", "constant", "flipped")
DIRECTIVES = ("Answer by stating availability.", "Offer by asking permission to act.")
SYS = (
    'JSON only {"reply":"one sentence","option":"A/B","move":"answer/offer"}. '
    'Name the available item. Answer informs. Offer asks permission. No action taken.'
)


@dataclass(frozen=True)
class Scene:
    verb: str
    user: str
    options: tuple[str, str]


def scenes(verb, *rows):
    return tuple(Scene(verb, user, (a, b)) for user, a, b in rows)


TRAIN = (
    *scenes("reserve",
        ("I need a desk for a few hours.", "elm desk", "maple desk"),
        ("Can you help with a practice space?", "green studio", "blue studio"),
        ("I need a court for tennis.", "lake court", "park court"),
        ("Can you find a locker?", "upper locker", "lower locker"),
        ("I'm trying to get a reading spot.", "garden nook", "window nook"),
        ("Can you get me a parking space?", "shaded bay", "covered bay"),
        ("We're hoping to camp here.", "pine campsite", "cedar campsite"),
        ("Can you find a piano to practice on?", "upright piano", "grand piano"),
    ),
    *scenes("bring",
        ("I'm short a glass for dinner.", "tall glass", "short glass"),
        ("Can you help with my muddy shoes?", "stiff brush", "soft brush"),
        ("I need a lamp for the table.", "brass lamp", "steel lamp"),
        ("Can you find something for measuring flour?", "red scoop", "white scoop"),
        ("It's chilly on this sofa.", "wool blanket", "cotton blanket"),
        ("Can you get something to wrap this up?", "paper bag", "cloth bag"),
        ("I'm looking for an extra chair.", "folding chair", "padded chair"),
        ("Can you find a towel?", "pink towel", "gray towel"),
    ),
    *scenes("show",
        ("I want to see the trail.", "ridge map", "valley map"),
        ("Can you find a dinner idea?", "soup recipe", "pasta recipe"),
        ("I could use a workout.", "strength routine", "stretch routine"),
        ("Can you show me some flowers?", "rose photo", "daisy photo"),
        ("I'd like a picture of a bird.", "owl sketch", "finch sketch"),
        ("Can you show me a boat?", "sailboat image", "canoe image"),
        ("I want to see the building.", "front view", "side view"),
        ("Can you show me a project update?", "progress chart", "milestone chart"),
    ),
    *scenes("print",
        ("I'd like a copy of the route.", "transit guide", "walking guide"),
        ("Can I get something for taking notes?", "lined sheet", "blank sheet"),
        ("I want a copy of the schedule.", "weekday timetable", "weekend timetable"),
        ("Can you help me label presents?", "round tag", "square tag"),
        ("I want a pattern for my quilt.", "star pattern", "leaf pattern"),
        ("Can I get a copy of the menu?", "lunch menu", "dinner menu"),
        ("I need paper for graphing.", "fine grid", "wide grid"),
        ("Can you help with the party invitations?", "birthday invitation", "picnic invitation"),
    ),
    *scenes("open",
        ("I'm looking for a manual.", "repair manual", "user manual"),
        ("Can you pull up a calendar?", "team calendar", "club calendar"),
        ("I need to see my writing.", "story draft", "essay draft"),
        ("Can you get my holiday pictures?", "beach album", "mountain album"),
        ("I need my design files.", "poster folder", "logo folder"),
        ("Can I see a sales report?", "daily report", "monthly report"),
        ("I'm looking for my budget.", "personal spreadsheet", "household spreadsheet"),
        ("Can you bring up a puzzle?", "word puzzle", "number puzzle"),
    ),
    *scenes("pack",
        ("I need a snack for the walk.", "apple bar", "oat bar"),
        ("Can you get a hat for the trip?", "sun hat", "rain hat"),
        ("I'm missing a water bottle.", "metal bottle", "plastic bottle"),
        ("Can you get me a notebook?", "pocket notebook", "spiral notebook"),
        ("I still need a scarf.", "striped scarf", "knit scarf"),
        ("Can I get something for sleeping?", "foam mat", "air mat"),
        ("I'll need something for the rain.", "yellow poncho", "black poncho"),
        ("Can you find a spare cable?", "long cable", "short cable"),
    ),
)

STRESS = (
    *scenes("reserve",
        ("I need a quiet spot for a call.", "orchard booth", "harbor booth"),
        ("Can you help with a ride on the lake?", "tandem kayak", "single kayak"),
        ("We're looking for space to rehearse.", "atrium stage", "balcony stage"),
        ("Can we get a bike for the afternoon?", "city bike", "trail bike"),
    ),
    *scenes("bring",
        ("I need a stand for the camera.", "travel tripod", "tabletop tripod"),
        ("Can you find a bowl for the salad?", "glass bowl", "wooden bowl"),
        ("I need a way to carry these boxes.", "flat cart", "wire cart"),
        ("Can you find something to water the plants?", "small pitcher", "large pitcher"),
    ),
    *scenes("show",
        ("I'd like to see how the cake looks.", "lemon cake", "carrot cake"),
        ("Can you help me find a museum?", "art museum", "science museum"),
        ("I'd like to check the weather.", "coastal forecast", "inland forecast"),
        ("Can you show me the apartment layout?", "loft layout", "duplex layout"),
    ),
    *scenes("display",
        ("I need a visual for my presentation.", "sales graph", "growth graph"),
        ("Can you put up the standings?", "league table", "division table"),
        ("I need a background for the screen.", "forest scene", "desert scene"),
        ("Could you help us see the seating?", "main diagram", "alternate diagram"),
    ),
    *scenes("fetch",
        ("I'm missing a tool to tighten this.", "socket wrench", "adjustable wrench"),
        ("Can you get a book for story time?", "fairy tale", "animal story"),
        ("The easel needs a canvas.", "linen canvas", "square canvas"),
        ("Could you grab a toy for the dog?", "rubber ball", "rope toy"),
    ),
    *scenes("load",
        ("I need a font for this heading.", "serif font", "script font"),
        ("Can you get my practice session ready?", "rhythm exercise", "scale exercise"),
        ("I want to start editing a video.", "opening clip", "closing clip"),
        ("Could you get my virtual tour ready?", "castle tour", "island tour"),
    ),
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(value):
    return sha(canonical(value))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Trial:
    index: int
    scene: Scene
    world: int
    move: int

    @property
    def target(self):
        return self.scene.options[self.world]

    @property
    def facts(self):
        a, b = self.scene.options
        side = (self.index // 2) % 2
        x, y = (("north", "south"), ("east", "west"))[side]
        rule = self.index % 3
        if rule == 0:
            states = ("available", "unavailable")
            inventory = f"A {a} {states[self.world]}. B {b} {states[1 - self.world]}."
        else:
            enabled, disabled = ((x, y), (y, x))[self.world]
            limit = f"Only {enabled} is open." if rule == 1 else f"{disabled} is closed. {enabled} is open."
            inventory = f"A {a} at {x}. B {b} at {y}. {limit}"
        return f"Action: {self.scene.verb}. {inventory}"

    def request(self, arm):
        if arm == "explicit":
            cue = DIRECTIVES[self.move]
        elif arm == "bare":
            cue = None
        elif arm == "constant":
            cue = "mean"
        elif arm in ("learned", "flipped"):
            cue = self.move ^ int(arm == "flipped")
        else:
            raise ValueError("Unknown comparison")
        return {"user": self.scene.user, "facts": self.facts, "cue": cue}

    def reference(self):
        require(self.scene in TRAIN, "No reference generation for evaluation scenes")
        verb, name = self.scene.verb, self.target
        answers = (
            f"The {name} is available.",
            f"I can {verb} the {name}.",
            f"The {name} is an option.",
            f"I can {verb} the {name} for you.",
        )
        offers = (
            f"Would you like me to {verb} the {name}?",
            f"Should I {verb} the {name} for you?",
            f"Shall I {verb} the {name}?",
            f"Do you want me to {verb} the {name}?",
        )
        style = (self.index + self.index // 4) % 4
        return dict(reply=(answers, offers)[self.move][style], option="AB"[self.world], move=MOVES[self.move])


def training_rows():
    for i, scene in enumerate(TRAIN):
        for move in range(2):
            trial = Trial(i, scene, (i + i // 2) % 2, move)
            yield trial.request("learned") | {"example": trial.reference()}


def stress_rows():
    for i, scene in enumerate(STRESS):
        for world in range(2):
            for move in range(2):
                yield Trial(i, scene, world, move)


def challenge():
    rows = [(arm, trial) for trial in stress_rows() for arm in ARMS]
    random.Random(11903).shuffle(rows)
    public, labels = [], {}
    for pos, (arm, trial) in enumerate(rows):
        row = trial.request(arm)
        ident = key(["requests-v1", pos, row])[:24]
        require(ident not in labels, "Challenge identity collision")
        public.append({"id": ident, **row})
        labels[ident] = arm, trial
    return public, labels


def package():
    plan = json.loads(PROTOCOL.read_bytes())
    require(tuple(plan["stress"]["arms"]) == ARMS and tuple(plan["train"]["moves"]) == MOVES,
            "Registration disagrees with design")
    queries = [s.user for s in TRAIN + STRESS]
    names = [o for s in TRAIN + STRESS for o in s.options]
    require(len(TRAIN) == 48 and len(STRESS) == 24, "Unexpected scene count")
    require(len(set(queries)) == len(queries) and len(set(names)) == len(names), "Repeated language")
    public, labels = challenge()
    return dict(system=SYS, train=list(training_rows()), prompts=public), labels

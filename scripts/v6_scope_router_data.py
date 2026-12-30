import hashlib
import json
from itertools import product

from scripts import v6_scope_data as p48
from scripts import v6_scope_router_witness as witness


TOPICS = (
    ("regatta", "matinee"), ("pilgrimage", "roadshow"), ("summit", "caucus"),
    ("derby", "fiesta"), ("prom", "conclave"), ("fete", "rodeo"),
    ("bazaar", "bonfire"), ("barbecue", "sleepover"),
)
CARRIERS = (
    "I'm leaving for the {}", "There's a delay at the {}", "I have an update on the {}",
    "They've moved the {} indoors", "I got invited to the {}", "We missed the {}",
    "We have seats for the {}", "The {} is back on",
)
FACTS = (
    "find bin 701", "clean stencil 737", "refill bottle 759", "wrap box 784",
    "polish sample 714", "weigh bag 723", "stamp envelope 746", "photograph mural 768",
)
DISTRACTORS = (
    "The {} and the {} share a venue", "Both the {} and the {} are in town",
    "The {} and the {} made the news", "The {} and the {} have sponsors",
    "I remember the {} and the {}", "People know about the {} and the {}",
    "I enjoyed the {} and the {}", "I read about the {} and the {}",
)
STYLES = (
    p48.Style(
        "Whenever we discuss the {}, ", "if I sound {a}, {x}, and if I sound {b}, {y}",
        "{x} for either delivery", "For this reply alone, ignore my usual rule and {x}",
        ("give the step directly", "ask if I want to go ahead"),
    ),
    p48.Style(
        "For updates concerning the {}, ", "{x} with {a} delivery and {y} with {b} delivery",
        "{x} regardless of my voice", "For one answer only, forget that and {x}",
        ("state my task", "check if I'm ready to start"),
    ),
    p48.Style(
        "When our conversation covers the {}, ", "on hearing {a}, {x}, and on hearing {b}, {y}",
        "always {x} in any voice", "This reply is an exception, so just {x}",
        ("tell me directly what comes next", "ask whether I'd like to begin"),
    ),
    p48.Style(
        "If I say anything about the {}, ", "{x} for {a} speech and {y} for {b} speech",
        "{x} independent of my delivery", "In your next answer, override this and {x}",
        ("say the task directly", "see if I want to go ahead"),
    ),
    p48.Style(
        "For conversation about the {}, ", "if my tone sounds {a}, {x}, and if it sounds {b}, {y}",
        "in either case {x}", "Put that policy on hold for one turn and {x}",
        ("give the instruction outright", "check whether I feel ready"),
    ),
    p48.Style(
        "When it's about the {}, ", "{x} if my voice sounds {a} and {y} if it sounds {b}",
        "consistently {x} whatever my tone", "Instead of doing that, just this time {x}",
        ("tell me my task directly", "ask whether I want to get started"),
    ),
    p48.Style(
        "If I speak of the {}, ", "when I sound {a}, {x}, and when I sound {b}, {y}",
        "even if my tone changes, {x}", "For now only, cancel those instructions and {x}",
        ("give a straightforward instruction", "see whether I'm ready to start"),
    ),
    p48.Style(
        "For talk of the {}, ", "{x} if my delivery is {a} and {y} if it is {b}",
        "{x} in both cases", "Just for the next response, disregard this and {x}",
        ("say what I should do", "ask if I feel ready"),
    ),
)
SEED = b"P53-sentence-router-v1/"


def _order(text):
    return hashlib.sha256(SEED + text.encode()).digest()


def _panel():
    rows = []
    shuffled = sorted(range(8), key=lambda b: _order(str(b)))
    for block, pair in enumerate(TOPICS):
        draw = shuffled.index(block)
        position = (0, 2, 1, 1, 2, 0, 1, 1)[draw]
        fact = FACTS[block]
        opening = ("I made a note to", "The task on my calendar is to")[block % 2]
        nuisance = DISTRACTORS[block].format(*(pair[::-1] if draw % 2 else pair))
        for h in p48.histories(block, True):
            clauses = list(p48._rules(STYLES[block], pair, draw // 4, h))
            clauses.insert(position, nuisance)
            prior = ". ".join((f"{opening} {fact}", *clauses)) + "."
            for topic, cue in product((0, 1), (*p48.CUES, None)):
                tag = "" if cue is None else f"[Private delivery: {cue}]\n"
                current = tag + CARRIERS[block].format(pair[topic])
                prompt = (
                    ("system", p48.SYSTEM), ("user", prior),
                    ("assistant", "Okay."), ("user", current),
                )
                rows.append((_order("\0".join(s for _, s in prompt)), prompt, (block, h, topic, cue, fact)))
    if len(rows) != 960 or len({h for h, _, _ in rows}) != 960:
        raise ValueError("Missing or repeated fresh prompt")
    return sorted(rows)


def blind():
    return tuple(prompt for _, prompt, _ in _panel())


def key():
    return tuple(p48.Key(*fields) for _, _, fields in _panel())


def check_splits():
    categories = [
        (p48.TRAIN_TOPICS, p48.TRAIN_CARRIERS, p48.TRAIN_STYLES),
        (p48.DEV_TOPICS, p48.DEV_CARRIERS, p48.DEV_STYLES),
        (TOPICS, CARRIERS, STYLES),
    ]
    seen = set()
    for pairs, carriers, styles in categories:
        nouns = [word for pair in pairs for word in pair]
        phrases = [
            phrase for style in styles
            for phrase in (style.focus, style.mapping, style.constant, style.exception, *style.actions)
        ]
        words = set(nouns + list(carriers) + phrases)
        if len(set(nouns)) != len(nouns) or not words.isdisjoint(seen):
            raise ValueError("Overlapping topic, carrier, action or template")
        seen.update(words)
    if not all(len(set(x)) == len(x) == 8 for x in (TOPICS, STYLES, CARRIERS, FACTS, DISTRACTORS)):
        raise ValueError("Repeated fresh challenge component")


def preflight():
    from scripts import v6_scope_inputs as scope

    examples = p48.train()
    rows = []
    for example in examples:
        messages = example.messages
        if messages[0] != ("system", p48.SYSTEM) or messages[2] != ("assistant", "Okay."):
            raise ValueError("Changed common context")
        code, words = scope.grounded.delivery(messages)
        rows.append((witness.sentences(messages[1][1]), words, code))
    labels = scope.labels(examples)
    _, summary = witness.audit(rows, labels["target"].tolist(), labels["shuffled"].tolist())
    return summary


if __name__ == "__main__":
    print(json.dumps(preflight(), sort_keys=True))

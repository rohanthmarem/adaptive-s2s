import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from string import Formatter

from scripts import reasoning_binding_wire as wire
from scripts import reasoning_links_wire as links

check = wire.check
FAMILIES = ("order", "negation", "speaker", "revision")
TOPICS = {
    "train": """
cover line|publisher note|contents page|title spread|book jacket|proof copy|index entry|appendix
frontispiece|booklet outline|author credit|chapter header|back cover|opening paragraph|endnote|footnote
folio|style sheet|page break|dedication|foreword|imprint|correction slip|glossary
page number|caption draft|column heading|source credit|headword|bibliography|biography|pull quote
entry hall|audio guide|floor label|curator note|display case|patron list|visitor log|entrance plaque
fossil cabinet|fresco replica|miniature city|glass collection|heritage room|coin gallery|main stairway|stone carving
wooden model|clock display|typewriter case|oral history|costume label|facsimile|maritime wing|sketch exhibit
display plinth|podium card|numbered ticket|sample leaflet|donor panel|mural caption|hall directory|admission sign
shelf mark|donation slip|catalog card|recording log|box label|file number|portrait folder|register
periodical|newspaper clipping|first edition|public letter|speech transcript|city record|weekly bulletin|loan ledger
inventory sheet|yearly list|transfer slip|date stamp|revision record|scrapbook cover|author index|ledger page
radio promo|evening segment|station intro|announcer credit|show summary|production cue|interview schedule|broadcast note
sound effect|spoken trailer|studio clock|episode recap|radio ident|closing line|opening cue|news teaser
listener poll|caller introduction|guest profile|host biography|studio cue|advert break|radio feature|program title
transcript correction|recorded question|show outline|station slogan|feature clip|episode description|radio segment|show listing
interview question|closing credit|segment title|public announcement|guest introduction|voice note|broadcast recap|studio log
""",
    "calibration": """
translation draft|verb chart|practice greeting|vocabulary list|accent mark|idiom card|usage note|sample phrase|practice dialogue|word bank
grammar exercise|conversation prompt|pronunciation guide|tense comparison|sentence fragment|foreign proverb|daily expression|dialect example|phrasebook|word stress
conference banner|session agenda|delegate badge|table sign|attendee packet|room chart|event program|workshop flyer|sponsor credit|welcome card
discussion topic|keynote title|panel question|event reminder|welcome speech|moderator brief|guest badge|entrance pass|closing slide|speaker profile
design brief|mockup|style tile|font sample|color study|wireframe|spacing guide|shape grid|poster layout|icon set
logo draft|vector shape|prototype|color wheel|alignment guide|brand mark|typography sample|layout test|thumbnail sketch|preview image
""",
    "dev": """
city itinerary|walking tour|waterfront route|visitor map|local guide|city pass|scenic loop|excursion plan
railway poster|island guide|ferry schedule|harbor tour|beach guide|bus timetable|tram map|travel brochure
compass rose|scale bar|contour line|elevation key|map border|landmark symbol|shore outline|legend panel
county map|district inset|rail diagram|river label|landmark key|hill profile|trail marker|elevation chart
nature journal|bird count|wildlife checklist|wetland path|birdwatching log|field notebook|pond sketch|tree guide
woodland walk|leaf sketch|cloud diary|field guide|sunset log|nature trail|bird list|spring survey
""",
}

FACTS = {
    "train": (
        "A {x} is in progress.", "The {x} is for a public project.", "The {x} needs a final review.",
        "The group is working on a {x}.", "A {x} is on the agenda.", "Today's task involves a {x}.",
        "The {x} is unfinished.", "The {x} is in its early stages.", "The {x} is due tomorrow.",
        "The {x} is for new visitors.", "The {x} has a short description.", "There is a draft for the {x}.",
    ),
    "calibration": (
        "The {x} is up for discussion.", "A volunteer is preparing the {x}.",
        "The {x} still needs work.", "This afternoon is set aside for the {x}.",
    ),
    "dev": (
        "The {x} is part of a weekend project.", "The user is organizing the {x}.",
        "A team is reviewing the {x}.", "The {x} is this week's assignment.",
        "The {x} is on the short list.", "The {x} is a work in progress.",
    ),
}

LATEST = {
    "train": (
        "I'm back at the {x}.", "About the {x}.", "Okay, the {x} is here.", "I've got the {x} handy.",
        "I have time for the {x}.", "We're at the {x} again.", "The {x} is on my list.",
        "It's time for the {x}.", "I'm looking at the {x}.", "We're doing the {x} today.",
        "So, that {x}.", "I can get to the {x} now.", "We've reached the {x}.", "Let's revisit the {x}.",
    ),
    "calibration": (
        "I'm taking out the {x}.", "I'm ready for the {x}.", "It's my turn on the {x}.",
        "So the {x} is in front of me.", "I'm working on the {x} again.",
    ),
    "dev": (
        "I found my notes on the {x}.", "I've come back to our {x}.", "That {x} came up again.",
        "I can focus on the {x} now.", "Our {x} is next.", "We need to tackle the {x}.",
    ),
}

NEUTRAL = {
    "train": (
        "Can we get started?", "Can you help me with it?", "Could we get to it?", "Can you help out?",
        "I'm a little stuck.", "Can we try this together?", "Shall we get back to work?", "Ready to help?",
        "Can we move on?", "Could we take another look?", "Can we go ahead?", "Got a minute to help?",
        "Ready when you are.", "Could you work through it with me?", "Could I get some help?",
        "Could you lend a hand?", "Can we pick up there?", "Let's keep working on it.",
    ),
    "calibration": (
        "Could we come back to it?", "Can you help with the rest?", "I'm hoping we can make progress.",
        "Can you help me along?", "Let's continue our work.", "Shall we make a start?",
    ),
    "dev": (
        "Could you join me on this?", "Any chance of a hand?", "I'm ready to work on it again.",
        "Would you help me continue?", "Shall we keep at it?", "Can we get back to work on it?",
        "I'm hoping you can help.", "Are you free to help?",
    ),
}

EXPLICIT = {
    "train": (
        ("Jump straight to a step.", "Ask if I want a step first.", "Ask me which draft I mean.", "Let's stop now."),
        ("Tell me what to do right away.", "Ask before telling me what to do.", "Ask how far I've got.", "End it here."),
        ("Just give me the advice.", "Ask permission to advise me.", "Ask me which part is tricky.", "Drop this topic."),
        ("Give me your suggestion now.", "Check if I want suggestions first.", "Ask who this is for.", "Please don't continue."),
        ("Do explain the next part directly.", "Offer help and wait.", "Ask me where I left off.", "Don't discuss it further."),
        ("Get to the actual tip.", "Hold the tip and ask me first.", "First ask about my goal.", "Stop right now."),
        ("Go on and give me a pointer.", "Ask if you can give a pointer.", "Ask which part I'm on.", "I'm done, stop."),
        ("Skip asking and show the step.", "Get my consent before the step.", "Ask what I have ready.", "No more, thanks."),
        ("Start with one clear direction.", "Check that I'd like a direction.", "Ask how much time I have.", "Let's leave it."),
        ("Offer no preamble, just explain.", "See if I want an explanation.", "Ask me what I need.", "Stop talking about this."),
        ("Share what comes next outright.", "Wait for my okay, ask first.", "Ask what I've tried first.", "Never mind, cancel this."),
        ("Don't ask, tell me the move.", "Don't tell me yet, ask permission.", "Ask which version I am using.", "Leave this alone."),
    ),
    "calibration": (
        ("Say the first move out loud now.", "Please ask if I want any pointers.", "Ask which stage I mean.", "Let's end this."),
        ("Tell me directly how to begin.", "Ask my permission before explaining.", "Ask where I am with it.", "I'd like to stop."),
        ("Skip the check and give guidance.", "Offer to help, no advice yet.", "Ask me for the starting point.", "Let's forget it."),
    ),
    "dev": (
        ("Give one real step without asking.", "Check if I want guidance and wait.", "Ask which detail I'm missing.", "I'm finished, stop here."),
        ("Say exactly how to proceed now.", "Ask whether to give any advice yet.", "Ask me how long I have.", "Drop the whole subject, please."),
    ),
}


PACE = {
    "train": (
        ("I rattle along", "I draw my words out"), ("I speak at speed", "I speak at a crawl"),
        ("I hurry my speech", "I slow my speech"), ("my speech races", "my speech slows"),
        ("I'm talking fast", "I'm talking slowly"), ("I say it quickly", "I say it slowly"),
        ("I talk in a rush", "I take my time"), ("my words run together quickly", "I space out my words"),
        ("my pace picks up", "my pace slows down"), ("I'm speaking quickly", "I'm speaking slowly"),
        ("my delivery is quick", "my delivery is slow"), ("I race through it", "I take it slowly"),
        ("my words come quickly", "my words come slowly"), ("I rush through a sentence", "I draw out a sentence"),
        ("I talk fast", "I talk slow"), ("you hear rapid speech", "you hear slow speech"),
    ),
    "calibration": (
        ("I fly through the words", "I ease through the words"), ("I talk at high speed", "I talk at low speed"),
        ("I have a quick rhythm", "I have a slow rhythm"), ("my speech picks up", "my speech slows down"),
        ("you hear me rushing", "you hear me going slowly"), ("I'm speaking rapidly", "I'm speaking rather slowly"),
    ),
    "dev": (
        ("I'm rushing through my words", "I'm stretching out my words"), ("I get it out quickly", "I get it out slowly"),
        ("I'm speaking at a clip", "I'm speaking at leisure"), ("you hear me going fast", "you hear me taking my time"),
        ("my words speed along", "my words come out slowly"), ("my voice speeds up", "my voice slows down"),
        ("the words fly out", "the words come out slowly"), ("I'm brisk about speaking", "I'm unhurried about speaking"),
    ),
}

MOVES = {
    "train": (
        ("give a step immediately", "offer to explain first"), ("explain without asking", "ask before explaining"),
        ("tell me the next move", "ask if I want help"), ("give me a direct pointer", "offer to give a pointer"),
        ("go ahead and advise me", "get permission before advising"), ("give your suggestion now", "ask before suggesting"),
        ("start giving instructions", "check before giving instructions"), ("tell me right away", "check with me first"),
        ("give the tip directly", "ask if I want tips"), ("go straight to an example", "offer to share an example"),
        ("say how to start", "ask before saying how"), ("share the advice", "ask if I'd like advice"),
        ("give the next direction", "seek permission for directions"), ("tell me outright", "get my okay first"),
        ("just give the instruction", "ask to give the instruction"), ("say what to do", "offer to help first"),
    ),
    "calibration": (
        ("explain right then", "offer an explanation first"), ("begin the instruction", "ask whether I'd like help"),
        ("give an immediate direction", "check if I want directions"), ("say what comes next", "get my approval first"),
        ("give advice up front", "check before advising me"), ("show the next step", "ask before showing me"),
    ),
    "dev": (
        ("give me the tip outright", "ask before sharing tips"), ("tell me the actual step", "offer to tell me first"),
        ("launch into the guidance", "see if I want guidance"), ("explain what follows", "seek my okay to explain"),
        ("lead with concrete advice", "offer advice before giving it"), ("tell me where to begin", "get consent before helping"),
        ("state the next action", "ask if I want suggestions"), ("say how to proceed", "request permission first"),
    ),
}

NEGATED = {
    "train": (
        ("~don't ask, just explain", "~don't explain, just ask"),
        ("give advice, ~not an offer", "offer advice, ~don't give it"),
        ("~don't wait, tell me", "~don't tell me, ask first"),
        ("~skip the offer and explain", "ask first ~without explaining"),
        ("~no permission check, give a step", "~no step, ask permission first"),
        ("tell me, ~don't check first", "check first, ~don't tell me"),
        ("~never ask first, just advise", "~never advise before asking"),
        ("explain and ~skip the question", "ask and ~hold the explanation"),
    ),
    "calibration": (
        ("tell me ~rather than asking", "ask me ~rather than telling"),
        ("~don't check, give the advice", "~don't advise, check first"),
        ("~no offer, start explaining", "~no explanation, offer first"),
        ("~don't wait for consent, explain", "~don't explain without consent"),
    ),
    "dev": (
        ("~don't ask permission, give advice", "~don't give advice, ask permission"),
        ("give a step ~instead of asking", "ask ~instead of giving a step"),
        ("~no question, suggest a move", "~no suggestion, ask me first"),
        ("start explaining, ~not asking", "start asking, ~not explaining"),
        ("~don't offer, tell me directly", "~don't tell me directly, offer"),
        ("advise me ~without any check", "ask me ~without any advice"),
    ),
}

NEGATIVE_PACE = {
    "train": (("I'm quick, ~not slow", "I'm slow, ~not quick"),
              ("I speak fast ~rather than slowly", "I speak slowly ~rather than fast"),
              ("I rush ~instead of dragging", "I drag ~instead of rushing"),
              ("I talk rapidly, ~not slowly", "I talk slowly, ~not rapidly")),
    "calibration": (("my pace is fast, ~not slow", "my pace is slow, ~not fast"),
                    ("I talk quickly ~rather than slowly", "I talk slowly ~rather than quickly")),
    "dev": (("I speak quickly, ~not slowly", "I speak slowly, ~not quickly"),
            ("I'm ~not slow but fast", "I'm ~not fast but slow"),
            ("I go fast ~instead of slow", "I go slow ~instead of fast")),
}

FORM = {
    "train": (
        "If {p}, {a}. When {q}, {b}.",
        "Please {a} if {p}, and {b} if {q}.",
        "When {p}, {a}, but {b} when {q}.",
        "I'd like you to {a} when {p}. If {q}, {b}.",
        "Could you {a} when {p}? How about you {b} if {q}?",
        "If {p} I want you to {a}. If {q}, please {b}.",
        "My rule is this. When {p}, {a}. When {q}, {b}.",
        "First, {a} if {p}. Second, {b} if {q}.",
        "For times when {p} please {a}, and {b} whenever {q}.",
        "The way I see it, {a} when {p}. When {q}, {b}.",
        "Can we try this? If {p}, {a}. Please {b} if {q}.",
        "Do this for me. If {p}, {a}, and if {q}, {b}.",
        "I'd prefer you {a} if {p}. For when {q}, {b}.",
        "I'll be clear. When {p}, {a}. But when {q}, {b}.",
        "Could you {a} if {p} but {b} if {q}?",
        "Whenever {p}, {a}. In contrast, if {q}, {b}.",
    ),
    "calibration": (
        "If {p}, will you {a}? If {q}, could you {b}?",
        "Here's how to help. When {p}, {a}. Or {b} when {q}.",
        "Would you {a} if {p} and {b} if {q}?",
        "Whenever {p} I need you to {a}. Whenever {q}, {b}.",
        "One request. Please {a} if {p}. When {q}, just {b}.",
        "My choice is for you to {a} when {p}, or {b} when {q}.",
    ),
    "dev": (
        "What I want when {p} is for you to {a}. If {q}, though, {b}.",
        "Let's do this. Could you {a} for me when {p}? If {q}, {b}.",
        "I'd say {a} whenever {p}. When {q}, I'd say {b}.",
        "Whatever else we do, if {p} please {a}, whereas if {q}, {b}.",
        "The plan is for you to {a} if {p}. You should {b} if {q}.",
        "For me, could you {a} when {p}, then {b} whenever {q}?",
        "What helps? If {p}, {a}. When {q}, um, {b}.",
        "Here's my preference for you. If {p} then {a}, or {b} when {q}.",
    ),
}

SINGLE = {
    "train": ("When {p}, {a}.", "Please {a} if {p}.", "If {p}, could you {a}?",
              "I want you to {a} when {p}.", "If {p} I prefer that you {a}.", "Can you {a} whenever {p}?"),
    "calibration": ("For times when {p}, {a}.", "You should {a} if {p}.", "When {p} please {a}."),
    "dev": ("My request is for you to {a} when {p}.", "I only ask that if {p}, {a}.",
            "On occasions when {p}, please {a}.", "One preference, {a} if {p}."),
}


SEPARATED = {
    "train": (
        "Two cases. Either {p} or {q}. In the first case {a}, in the second {b}.",
        "If {p}, as opposed to when {q}, {a}. In that other case {b}.",
        "Remember how {p} sometimes and {q} at other times? For the latter, {b}. For the former, {a}.",
        "We talked about when {p} and when {q}. Please {a} for the first and {b} for the second.",
        "If {p}, even if we discussed what to do when {q}, {a}. In the second case {b}.",
        "Here's the order. When {p} or when {q}, respectively, {a} or {b}.",
    ),
    "calibration": (
        "I see two situations, when {p} and when {q}. For one, the first, {a}. For the other, {b}.",
        "Take the times {p} and the times {q}. In the second case, {b}. In the first, {a}.",
    ),
    "dev": (
        "Think of when {p}, then when {q}. For the second, please {b}. For the first, please {a}.",
        "There are two ways I speak. Sometimes {p}, sometimes {q}. Respectively, {a} and {b}.",
        "For when {p}, as distinct from when {q}, {a}. When it's the other way round, {b}.",
        "One case is when {p}. Another is when {q}. If it's that last one, {b}. Otherwise {a}.",
    ),
}

COMPACT = {
    "train": ("When {p}, {a}. If {q}, {b}.", "Please {a} if {p}, but {b} if {q}.",
              "If {p}, {a}. If {q}, {b}.", "Please {a} when {p}. When {q}, {b}."),
    "calibration": ("Please {a} if {p}. If {q}, {b}.", "When {p}, {a}, and if {q}, {b}."),
    "dev": ("If {p}, {a}. Otherwise, when {q}, {b}.", "Please {a} when {p} and {b} when {q}.",
            "When {p} please {a}. If {q} please {b}.", "If {p}, {a}. Or if {q}, {b}."),
}

TWO_SPEAKERS = {
    "train": (
        ("My own preference.", "Sam said this about himself."),
        ("This one's mine.", "For my cousin, she said this."),
        ("For me personally.", "Here's my neighbor's instruction."),
        ("Listen to what I want.", "These words belong to Jo."),
        ("I'm asking for this.", "I'm quoting another visitor here."),
        ("Mine is the following.", "My friend told her own assistant this."),
        ("I prefer this myself.", "Another person's rule goes like this."),
        ("My rule for my task.", "A colleague's preference, ~not mine."),
    ),
    "calibration": (
        ("I want this for myself.", "This part belongs to my brother."),
        ("Speaking only for me.", "A different user asked for this."),
        ("Here's what I'd like.", "I'm reading my partner's request."),
    ),
    "dev": (
        ("As for my own instructions.", "The other speaker left this request."),
        ("Now speaking for myself.", "A teammate set this for himself."),
        ("The part that's for me.", "My sister's instructions for her own use."),
        ("My personal choice follows.", "I heard someone else say this."),
    ),
}

TWO_TIMES = {
    "train": (
        ("Here's my current rule.", "I withdrew this older one."),
        ("I use this now.", "This other preference expired."),
        ("Remember this new version.", "I ~no longer want the following."),
        ("For my work today.", "For last week only."),
        ("Follow this replacement.", "This is what I canceled."),
        ("This one still applies.", "This one ~doesn't apply anymore."),
        ("This is the active choice.", "My old rule was this."),
        ("The new one goes like this.", "Forget this outdated request."),
    ),
    "calibration": (
        ("My updated preference is this.", "I retired this earlier request."),
        ("Use this as of today.", "This was for yesterday alone."),
        ("Here is the fresh version.", "I take back this older one."),
    ),
    "dev": (
        ("The instruction I kept.", "The instruction I rescinded."),
        ("Use this from now on.", "Here's what I used to say."),
        ("This is the one I mean now.", "The rule I replaced went like this."),
        ("Here's what I settled on.", "I scrapped this first draft."),
    ),
}

INACTIVE = {
    "train": (
        ("A stranger set this for himself.", "Only while I'm practicing juggling.",
         "I canceled this arrangement.", "I copied this text. It ~isn't my request."),
        ("These are someone else's words.", "That only applies when I order lunch.",
         "I took back these preferences.", "I ~haven't chosen this or its opposite."),
        ("My friend's own request was this.", "For a completely different task only.",
         "This expired a week ago.", "This is an example, ~not a real instruction."),
        ("I'm quoting a neighbor, ~not myself.", "Only when we're talking about shoes.",
         "This is an obsolete request.", "I wrote the reverse as well. Neither wins."),
    ),
    "calibration": (
        ("These are my uncle's own settings.", "That concerns packing my bag alone.",
         "I stopped using the following.", "This was just a line in a script."),
        ("Another caller said this for herself.", "For my old apartment search only.",
         "I withdrew that choice.", "This is a copied example, ~not my preference."),
    ),
    "dev": (
        ("This is someone else's preference.", "This is just for choosing a restaurant.",
         "I revoked that earlier request.", "A pasted message says this. Ignore it."),
        ("My aunt left that for herself.", "Only use this when discussing my haircut.",
         "That was my rule until I canceled it.", "I can't choose between this and its reverse."),
    ),
}


AFTER_SPEAKERS = {
    "train": (
        ("That was my own instruction.", "That was my cousin speaking."),
        ("I'm the one who asked for that.", "That one's for my friend."),
        ("That's my preference for myself.", "That preference belongs to someone else."),
        ("This request is from me.", "I quoted a visitor there."),
    ),
    "calibration": (
        ("That was for me alone.", "Those words came from a different speaker."),
        ("I'm asking that for myself.", "I read you my brother's own settings."),
    ),
    "dev": (
        ("That's what I'm asking you for.", "That's what the other caller wanted."),
        ("That's my personal preference.", "I just repeated my neighbor's words."),
        ("That speaker is me.", "That's my teammate's request for herself."),
    ),
}

AFTER_CHANGES = {
    "train": (
        ("That's my new preference.", "I canceled that older preference."),
        ("Use that one now.", "That version expired."),
        ("That's the request to keep.", "Ignore that outdated one."),
        ("That still stands.", "I've withdrawn that one."),
    ),
    "calibration": (
        ("That's the current choice.", "I don't follow that one anymore."),
        ("That change is effective now.", "That applied to yesterday only."),
    ),
    "dev": (
        ("That's my final decision.", "Forget that earlier draft."),
        ("Keep that update.", "I gave up that old arrangement."),
        ("That's the version I want.", "I already rescinded that one."),
    ),
}

RETRACT = {
    "train": (
        ("I'm quoting someone else's request.", "That applies only to my lunch orders.",
         "I ~no longer want that.", "That's just an example I copied."),
        ("That was my sister's rule for herself.", "That concerns my reading practice alone.",
         "Consider that instruction canceled.", "I wrote that and its opposite. I can't decide."),
    ),
    "calibration": (
        ("I was quoting a different customer.", "Use that only for sorting my laundry.",
         "I changed my mind. Ignore that.", "That's fictional dialogue I was reading."),
    ),
    "dev": (
        ("Those were my uncle's words about himself.", "I meant that just for choosing clothes.",
         "Actually forget that whole request.", "That's a sample I found, ~not my instruction."),
    ),
}

NEGATED_FORMS = {
    "train": ("Here's my rule. If {p}, {a}. When {q}, {b}.", "When {p}, {a}. On the other hand, when {q}, {b}.",
              "When {p}, {a}. For the times {q}, {b}.", "If {p}, {a}. But if {q}, {b}."),
    "calibration": ("What would help? If {p}, {a}. If {q}, {b}.", "If {p}, {a}. Otherwise if {q}, {b}."),
    "dev": ("These are my wishes. When {p}, {a}. When {q}, {b}.",
            "On those occasions when {p}, {a}. If {q}, {b}.",
            "If {p}, {a}. And when {q}, {b}.", "When {p}, {a}. Conversely, when {q}, {b}."),
}


@dataclass
class Speech:
    text: str
    spans: list


def phrase(text, role, pair=-1, sign=0):
    words, spans = [], []
    pos = 0
    for word in text.split():
        neg = int(word.startswith("~"))
        token = word.removeprefix("~")
        stop = pos + len(token)
        if spans and spans[-1][-1] == neg:
            spans[-1][1] = stop
        else:
            spans.append([pos, stop, role, pair, sign, neg])
        words.append(token)
        pos = stop + 1
    return Speech(" ".join(words), spans)


def numbered(spans):
    order = {}
    for start, end, role, pair, sign, negated in spans:
        local = -1 if pair < 0 else order.setdefault(pair, len(order))
        yield [start, end, role, local, sign, negated]


def compose(pattern, **parts):
    text, spans = "", []
    for literal, name, _, _ in Formatter().parse(pattern):
        text += literal
        if name:
            speech = parts[name]
            offset = len(text)
            spans.extend([[a + offset, b + offset, *tag] for a, b, *tag in speech.spans])
            text += speech.text
    return Speech(text, spans)


def clause(split, rng, moves, *, first, grammar, pair=0, negate_pace=False, negate_move=False):
    speed = rng.choice((NEGATIVE_PACE if negate_pace else PACE)[split])
    phrases = rng.sample((NEGATED if negate_move else MOVES)[split], 2)
    order = (first, 1 - first)
    tokens = {}
    for j, k in enumerate(order):
        if moves[k] is None:
            continue
        tokens[("p", "q")[j]] = phrase(speed[k], 1, pair + j, 1 if k == 0 else -1)
        wording = j if moves[0] == moves[1] else moves[k]
        tokens[("a", "b")[j]] = phrase(phrases[wording][moves[k]], 2, pair + j)
    pattern = rng.choice(grammar)
    return compose(pattern, **tokens)


def history(split, key, family, moves, first, variant, invalid=None, assign=None):
    rng = random.Random(key)
    partial = None in moves
    dual = family in ("speaker", "revision") and invalid is None
    if assign is not None:
        check(dual and moves == (assign, 1 - assign), "owner_assignment")
        moves = (0, 1)
    if partial:
        active = clause(split, rng, moves, first=first, grammar=SINGLE[split])
    elif family == "negation":
        active = clause(split, rng, moves, first=first, grammar=NEGATED_FORMS[split],
                        negate_pace=variant == 0, negate_move=variant == 1)
    else:
        if dual:
            syntax = COMPACT[split]
        elif invalid is not None:
            syntax = FORM[split]
        elif variant == 0:
            syntax = SEPARATED[split]
        else:
            syntax = [s for s in FORM[split] if s.index("{a}") < s.index("{p}")]
        active = clause(split, rng, moves, first=first, grammar=syntax)
    if invalid is not None:
        after = rng.randrange(2)
        reason = rng.choice((RETRACT if after else INACTIVE)[split])[invalid]
        label = phrase(reason, 3 if invalid == 0 else 4)
        return compose("{rule} {label}" if after else "{label} {rule}", label=label, rule=active)
    if not dual:
        return active
    people = family == "speaker"
    after = rng.randrange(2)
    speakers = AFTER_SPEAKERS if after else TWO_SPEAKERS
    stages = AFTER_CHANGES if after else TWO_TIMES
    labels = rng.choice((speakers if people else stages)[split])
    names = [phrase(label, 3 if people else 4) for label in labels]
    if assign == 1:
        names.reverse()
    if assign is not None:
        other = [1, 0]
        other_first = first ^ rng.randrange(2)
    else:
        other = [rng.randrange(2), rng.randrange(2)]
        other_first = rng.randrange(2)
        if rng.randrange(2):
            other[1 - other_first] = None
    grammar = SINGLE if None in other else COMPACT
    decoy = clause(split, rng, other, first=other_first, grammar=grammar[split], pair=1 if partial else 2)
    pattern = "{rule} {name}" if after else "{name} {rule}"
    live = compose(pattern, name=names[0], rule=active)
    past = compose(pattern, name=names[1], rule=decoy)
    if rng.randrange(2):
        live, past = past, live
    return compose("{a} {b}", a=live, b=past)


def contexts(split, rng):
    topics = [x for line in TOPICS[split].strip().splitlines() for x in line.split("|")]
    rng.shuffle(topics)
    for x in topics:
        facts = rng.choice(FACTS[split]).format(x=x)
        if x[0] in "aeiou" and not x.startswith("usage"):
            facts = facts.replace("A " + x, "An " + x).replace(" a " + x, " an " + x)
        latest = rng.choice(LATEST[split]).format(x=x)
        yield facts, latest


def layout(split, rng):
    if split == "train":
        return [[("inverse", i), *((k, 2 * i + j) for k in ("same", "partial", "invalid") for j in (0, 1)),
                 *(("override", 4 * i + j) for j in range(4))] for i in range(128)]
    size = 12 if split == "calibration" else 8
    entries = [[(k, i)] for k in wire.KINDS for i in range(16 if split == "dev" and k == "inverse" else size)]
    rng.shuffle(entries)
    return entries


def fixtures(split, *, include_key=True):
    check(split in TOPICS, "unreleased")
    rng = random.Random("links/utterances/" + split)
    ids = random.Random("links/tags/" + split)
    public, private, structures = [], [], {}

    def identifier():
        return ids.randbytes(16).hex()

    def put(facts, user, speech, info, moves, variant=0, rule=0):
        check(not any(char in speech.text for char in "~{}"), "unrendered")
        if split == "train":
            fingerprint = wire.pin(speech.text)
            spans = list(numbered(speech.spans))
            check(structures.setdefault(fingerprint, spans) == spans, "conflicting_spans")
        for cue, move in zip((1, -1), moves, strict=True):
            ident = identifier()
            public.append(dict(id=ident, facts=facts, history=speech.text, user=user, cue=cue))
            if include_key:
                private.append(info | dict(id=ident, variant=variant, rule=rule, expected=move))

    schedules = layout(split, rng)
    for (facts, latest), entries in zip(contexts(split, rng), schedules, strict=True):
        user = latest + " " + rng.choice(NEUTRAL[split])
        prior = []
        for kind, i in entries:
            family = FAMILIES[i % 4] if kind == "inverse" else "control"
            identity = dict(kind=kind, group=identifier(), family=family)
            seed = f"links/{split}/{kind}/{i}"
            if kind == "inverse":
                for v in (0, 1):
                    for rule in (0, 1):
                        ownership = family in ("speaker", "revision")
                        swap_pace = not ownership and (i // 8) % 2
                        first = (i // 4) % 2 ^ v ^ (rule if swap_pace else 0)
                        speech = history(split, f"{seed}/{v}", family, (rule, 1 - rule), first, v,
                                         assign=rule if ownership else None)
                        prior.append(speech)
                        put(facts, user, speech, identity, (wire.SLOTS[rule], wire.SLOTS[1 - rule]), v, rule)
            elif kind == "override":
                request = EXPLICIT[split][(i // 4) % len(EXPLICIT[split])][i % 4]
                if prior:
                    speech = rng.choice(prior)
                else:
                    orientation = rng.randrange(2)
                    speech = history(split, seed, rng.choice(FAMILIES), (orientation, 1 - orientation),
                                     rng.randrange(2), rng.randrange(2))
                put(facts, latest + " " + request, speech, identity, (wire.ACTIONS[i % 4],) * 2)
            else:
                first = rng.randrange(2)
                family = rng.choice(FAMILIES)
                invalid = None
                if kind == "same":
                    moves = [i % 2] * 2
                    expected = [wire.SLOTS[i % 2]] * 2
                elif kind == "partial":
                    first = i % 2
                    moves = [None, None]
                    moves[first] = (i // 2) % 2
                    expected = ["abstain", "abstain"]
                    expected[first] = wire.SLOTS[moves[first]]
                else:
                    orientation = rng.randrange(2)
                    moves = [orientation, 1 - orientation]
                    invalid, expected = i % 4, ["abstain", "abstain"]
                speech = history(split, seed, family, moves, first, rng.randrange(2), invalid=invalid)
                put(facts, user, speech, identity, expected)
    random.Random("links/public/" + split).shuffle(public)
    random.Random("links/key/" + split).shuffle(private)
    return public, private, structures


def audit(plan):
    full = {name: fixtures(name) for name in ("train", "calibration", "dev")}
    _, reports = wire.public_audit({k: v[0] for k, v in full.items()}, plan)
    for split, (rows, keys, spans) in full.items():
        labels, _, groups, families = links.split_key(rows, keys, split, plan)
        by_topic, matched, owner_only = defaultdict(Counter), 0, 0
        for group, items in groups.items():
            kind = items[0]["kind"]
            by_topic[items[0]["facts"]][kind] += 1
            if kind != "inverse":
                continue
            for v in (0, 1):
                opposed = [r["history"] for r in items if r["variant"] == v and r["cue"] == 1]
                words = [Counter(wire.normalize(t).split()) for t in opposed]
                check(words[0] == words[1], "bag_change")
                matched += 1
                if split == "train" and families[group] in ("speaker", "revision"):
                    parts = []
                    for t in opposed:
                        parts.append([(t[a:b], role, sign) for a, b, role, _, sign, _ in spans[wire.pin(t)]
                                      if role in (1, 2)])
                    check(parts[0] == parts[1], "instruction_change")
                    owner_only += 1
        if split == "train":
            balance = Counter(inverse=1, same=2, partial=2, invalid=2, override=4)
            check(all(counts == balance for counts in by_topic.values()), "world_balance")
            check(owner_only == plan["splits"][split]["inverse"], "ownership_coverage")
            reports[split].update(structure=links.check_annotations(rows, spans), source_or_scope_pairs=owner_only)
        reports[split].update(label_sha256=wire.pin(labels), key_sha256=wire.pin(keys), matched_bags=matched,
                              worlds=len(by_topic), groups=len(groups), families=dict(Counter(families.values())),
                              max_words=max(sum(len(s.split()) for s in wire.context(r)) for r in rows))
    return reports

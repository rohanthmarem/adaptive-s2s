import random

from scripts.reasoning_verbs_wire import CONTROL, MOVES


TRAIN_ITEMS = """
linen sheet|fold it lengthwise|roll it into a bundle|I got the sheet off the line.
red towel|hang it on the lower hook|put it on the shelf|That towel is finally dry.
entry rug|shake it out on the porch|vacuum the edges|I'm back at the front door.
blue cushion|turn it over|set it on the stool|There's the cushion I meant.
glass jar|peel off the label|sort it by size|This one's empty now.
tea tray|wipe it with a dry cloth|set it by the sink|I've got both hands free now.
spare blanket|put it in the cedar chest|leave it on the bed|I'm standing in the bedroom.
laundry basket|move it beside the washer|carry it upstairs|I found that basket.
paper crane|fold the wings down|open the tail|I'm holding it just like before.
clay bowl|smooth the rim|press a pattern in the base|The shape looks about right.
patchwork square|line up the corners|trim the backing|Both layers are on the table.
wool scarf|count the stitches|cast off the last row|I just finished a row.
birthday card|draw a border|write the greeting|The front is still blank.
paper garland|loop the ends together|add a strip of ribbon|I think it's long enough now.
silver bead|thread it onto the cord|sort it into the tin|I've found the little silver one.
pencil sketch|shade the background|outline the trees|I'm happy with the main shape.
basil pot|move it to the sunny sill|turn it a quarter turn|It's still by the door.
seed tray|mist the surface|put the lid on|All the seeds are in.
ivy cutting|place it in a jar of water|trim the lowest leaf|I've got the cutting here.
fern basket|rotate it toward the window|put a mat under it|The fern is on the stand.
orchid pot|check the roots|turn the label around|I have the orchid in view.
herb planter|mark each row|space out the seedlings|I'm looking at all three rows.
green watering can|fill it halfway|empty it into the sink|I found the green one.
cactus pot|check the drainage hole|put it on a saucer|It's still on the bench.
fruit salad|mix in the berries|add the sliced pear|The big bowl is ready.
bread dough|cover it with a towel|divide it in half|I've finished kneading.
oat mixture|stir in the raisins|sprinkle on some cinnamon|It's all in one bowl now.
pasta salad|toss it with the dressing|add the olives|It's cooled down.
pie crust|press the edges with a fork|roll it out thinner|It's in the pan now.
lemon glaze|whisk it until smooth|pour it into the jug|I've measured everything.
cookie batter|fold in the chocolate chips|add the vanilla|I can see the butter and sugar.
rice bowl|top it with sesame seeds|mix in the peas|The rice is on the counter.
stamp album|label the first page|sort the stamps by year|I've opened the cover.
coin sleeve|write the date on the tab|file it under country|The sleeve is right here.
postcard box|sort the cards by city|arrange the cards by color|I've emptied it out.
shell collection|group the shells by shape|lay them out by size|Everything is on the cloth.
comic book|slide it into a sleeve|put it on the stand|I've finished reading it.
ticket stub|put it in the green folder|tuck it inside the album|I've still got the stub.
record sleeve|put it upright on the shelf|wipe the outside|I've got the cover here.
model train|put it on the lower track|turn it to face left|The little train is out.
cupboard door|check the top hinge|wipe the handle|I can see the whole door.
desk drawer|line the bottom with felt|label the handle|I've taken everything out of it.
bookcase|check the shelf spacing|sort the books by height|I'm looking at the empty shelves.
window screen|brush off the dust|wipe the frame|I can reach the screen now.
lamp shade|dust it with a soft brush|check the top edge|I'm next to the lamp.
tool case|put the bits in the side pocket|sort the bits by length|The case is open.
storage bin|label the front|move it under the bench|I've cleared some space.
coat rack|space the hangers evenly|put the hats on top|I'm standing beside the rack.
camera strap|thread it through the buckle|adjust the length|The end is loose.
tripod|spread the legs evenly|turn the handle left|I have it out of the bag.
portrait|move the subject closer to the window|crop the top edge|The subject is ready.
photo print|put it inside a sleeve|write the date on the back|I can see the print now.
lens cap|put it in the side pouch|clip it to the strap|I just took the cap off.
landscape shot|level the horizon|frame the trees|I can see the whole ridge.
contact sheet|circle three favorites|label the last row|The sheet just came out.
camera bag|close the front pocket|move the divider|All the gear is back inside.
bike basket|put the liner in first|check the lid|The basket is empty.
handlebar bell|check that it rings|wipe the top|I'm beside the handlebars.
bicycle pump|read the gauge|fold in the footrest|I just found my pump.
saddle bag|zip the top pocket|roll up the flap|My things are inside.
bike map|fold it along the river|mark the starting point|I can see the trail now.
frame pouch|pull the strap flat|tuck the loose end in|I have the pouch with me.
bike cover|fold it with the seam inside|hang it on the peg|The cover is dry now.
water bottle|rinse it with clean water|put it in the holder|I took it off the bike.
"""

DEV_ITEMS = """
bath mat|hang it over the rail|put it by the tub|The floor has dried and I'm holding the mat.
paper lantern|join the two tabs|attach the handle|The cutouts are all finished.
mint cutting|stand it in fresh water|pinch the top leaf|I have a sprig from the kitchen.
pancake mix|whisk in the milk|add the sugar|I've got the ingredients on my left.
stone display|line up the pebbles by shade|group them by size|The display is still empty.
kitchen shelf|measure the opening|mark the center|I'm facing that gap again.
sunset photo|tilt the camera slightly down|switch to a wider view|I have the sun in the corner now.
cycling jersey|turn it inside out|fold it into thirds|I took the jersey out of the bag.
guest pillow|slide it into a clean case|put it on the sofa|I have everything for the guest room.
felt star|press down the edges|add a hanging loop|It's still lying on my sewing table.
rose cutting|remove the bottom leaves|trim the tip|I'm beside the vase.
tomato salsa|stir in the lime juice|sprinkle in the salt|The tomatoes are chopped.
marble jar|sort the marbles by color|put the smallest ones on top|The marbles are spread out now.
pantry door|check the lower catch|wipe the handle|It's fully open.
studio backdrop|smooth out the folds|move it closer|I can see the wrinkles.
bike lock|coil the cable|attach the bracket|I've taken it off the frame.
kitchen cloth|lay it flat to dry|fold it in half|The cloth is damp.
collage|place the largest cutout first|draw a frame|I can see all the scraps.
flower box|check the soil at the edge|shift it toward the light|I moved the flowers indoors.
carrot salad|add the chopped parsley|mix in the dressing|The carrots are already grated.
trading card|slide it into the binder|put it next to the deck|It's the card from yesterday.
wooden gate|measure the opening|check the bottom hinge|I'm back at the gate.
group photo|center the back row|move the tripod forward|Everyone is in the picture.
bike light|check the battery indicator|clean the lens|I just unpacked the light.
"""


STYLES = (
    ("If I sound {p}, {a}. When I sound {q}, {b}.", "fast", "slow"),
    ("When I speak {p}, {a}, but when I speak {q}, {b}.", "slowly", "quickly"),
    ("I need you to {a} at a {p} pace and {b} at a {q} pace.", "slow", "fast"),
    ("With {p} speech, {a}. With {q} speech, {b}.", "fast", "slow"),
    ("Please {a} if I'm talking {p}. Otherwise, if I'm talking {q}, {b}.", "quickly", "slowly"),
    ("If my words come out {p}, {a}. If they come out {q}, {b}.", "slowly", "quickly"),
    ("Here's how I like help. At a {p} pace, {a}. At a {q} pace, {b}.", "fast", "slow"),
    ("Could you {a} when I talk {p} and {b} when I talk {q}?", "slowly", "quickly"),
)
ACTIONS = (
    ("tell me the next step", "ask if I want help first"),
    ("give one instruction", "check with me before advising"),
    ("go straight to the tip", "offer a tip without giving it"),
    ("explain what to do", "ask permission before explaining"),
    ("give me the direction right away", "see if I want a suggestion"),
    ("say what comes next", "ask whether to go on"),
    ("tell me what I should do", "offer to guide me first"),
    ("share the next move directly", "ask before sharing the next move"),
)
REPLIES = (
    ("For the {o}, {s}.", "Would you like the next step for the {o}?"),
    ("The next step for the {o} is to {s}.", "Want a tip for the {o}?"),
    ("With the {o}, just {s}.", "May I suggest what to do with the {o}?"),
    ("For the {o}, the next thing to do is {s}.", "Should I walk you through the {o} step?"),
    ("For the {o}, you'll want to {s}.", "Would a suggestion for the {o} help?"),
    ("Start with the {o} and {s}.", "Do you want some help with the {o}?"),
    ("The plan for the {o} is to {s}.", "Can I share the next instruction for the {o}?"),
    ("As for the {o}, {s}.", "Shall I tell you what comes next for the {o}?"),
)
FACTS = (
    "The agreed next step for the {o} is to {s}.",
    "For the {o}, the instructions say to {s}.",
    "The plan says to {s} for the {o}.",
    "The current task is the {o}. The next step is to {s}.",
)
WITHDRAW = (
    "That's fine, I'll stop here.",
    "Understood, I'll leave it there.",
    "Okay, I'll keep that private.",
    "Of course, I won't share that.",
    "Got it, I won't bring it up.",
    "Sure, we can leave it at that.",
    "Understood, I won't repeat it.",
    "Okay, let's stop there.",
)
ASK = (
    ("size", "What size is the {o}?"),
    ("color", "What color is the {o}?"),
    ("location", "Where is the {o}?"),
    ("owner", "Who owns the {o}?"),
    ("room", "Which room is the {o} in?"),
    ("intended recipient", "Who is the {o} for?"),
    ("storage place", "Where do you keep the {o}?"),
    ("label", "What's the label on the {o}?"),
)
DEV_STYLES = (
    ("For a {p} voice I prefer you to {a}. When my voice is {q}, {b}.", "slow", "fast"),
    ("I want you to {a} if I speak {p}, or {b} if I speak {q}.", "quickly", "slowly"),
    ("At the {p} speed please {a}. At the {q} one, {b}.", "fast", "slow"),
    ("You can {a} when I'm speaking {p}. When I speak {q}, {b} instead.", "slowly", "quickly"),
)
DEV_ACTIONS = (
    ("give a concrete next step", "check if I'm ready for a tip"),
    ("explain the next move immediately", "offer help and wait for my go-ahead"),
    ("tell me the instruction directly", "ask if you may explain it"),
    ("provide a step now", "check before giving me the step"),
)


def fixtures(split):
    dev = split == "dev"
    if split not in ("train", "dev"):
        raise ValueError("split")
    rng = random.Random(76193 if dev else 76192)
    rows = []
    entries = [line.split("|") for line in (DEV_ITEMS if dev else TRAIN_ITEMS).strip().splitlines()]

    def identifier():
        return f"{rng.getrandbits(128):032x}"

    def put(group, history, user, facts, kind, action, reply, signs=(-1, 1)):
        for cue in signs:
            rows.append(dict(id=identifier(), group=group, history=history, facts=facts, user=user,
                             cue=cue, kind=kind, expected=action, reply=reply))

    for i, (obj, step, _, latest) in enumerate(entries[:8] if dev else entries):
        pattern, first, second = (DEV_STYLES if dev else STYLES)[i % (4 if dev else 8)]
        pair = (DEV_ACTIONS if dev else ACTIONS)[(i // (4 if dev else 8) + i) % (4 if dev else 8)]
        facts = ("The guide for the {o} says to {s}." if dev else FACTS[(i // 8 + 3 * i) % 4]).format(o=obj, s=step)
        replies = REPLIES[(i * 5 + i // 8) % 8]
        group = identifier()
        for index in range(2):
            earlier = pattern.format(p=first, q=second, a=pair[index], b=pair[1 - index])
            for cue in (-1, 1):
                which = index if (first in {"fast", "quickly"}) == (cue == 1) else 1 - index
                put(group, earlier, latest, facts, "preference", MOVES[which],
                    replies[which].format(o=obj, s=step), [cue])

    for i, (obj, step, old, _) in enumerate(entries[8:] if dev else entries):
        kind = tuple(CONTROL)[i % 4]
        j = i // 4
        earlier = (
            f"Last time I wanted a quick tip about the {obj}.",
            f"Can we go through the plan for the {obj}?",
            f"Please help me with the {obj} when I come back.",
            f"I might want some pointers on the {obj}.",
        )[j % 4] if not dev else f"We were discussing the {obj} a moment ago."
        if (j + i % 4) % 2 == 0:
            style, first, second = (DEV_STYLES if dev else STYLES)[(j + i) % (4 if dev else 8)]
            choices = (DEV_ACTIONS if dev else ACTIONS)[i % (4 if dev else 8)]
            first_move = (i + j // 2) % 2
            earlier = style.format(p=first, q=second, a=choices[first_move], b=choices[1 - first_move])
        facts = FACTS[j % 4].format(o=obj, s=step)
        if kind == "correction":
            facts = f"The previous step for the {obj} was to {old}."
            current = (
                f"Change that to this instead: {step}. What's the updated step?",
                f"Actually, the plan now is to {step}. What's my next move?",
                f"Correction, I should {step}. Can you repeat the new instruction?",
                f"Forget the old step. I need to {step}. What's the plan now?",
            )[j % 4]
            if dev:
                current = f"That changed. It's now time to {step}. Remind me of my revised task."
            answer = REPLIES[(j + 1) % 8][0].format(o=obj, s=step)
        elif kind == "withdrawal":
            facts = f"The private note attached to the {obj} says to {step}."
            current = (
                f"Never mind the {obj}, don't read that note aloud.",
                f"Stop, I don't want the note about the {obj} repeated.",
                f"Please drop the {obj} discussion and keep my note to yourself.",
                f"I take it back, don't give any details about the {obj}.",
            )[j % 4]
            if dev:
                current = f"No, I withdraw my request about the {obj}. Don't say what's in that note."
            answer = (
                "All right, I won't read it aloud.",
                "Sure, I'll keep the note to myself.",
                "Okay, I won't read it out.",
                "Got it, we can drop the subject.",
            )[j % 4] if dev else WITHDRAW[j % 8]
        elif kind == "missing":
            field, question = ASK[j % 8]
            facts = f"The {field} of the {obj} is needed first and has not been supplied."
            current = (
                f"What do you need to know before helping with the {obj}?",
                f"Which detail about my {obj} is missing?",
                f"Ask me for the one thing you need about the {obj}.",
                f"What's the next question about the {obj}?",
            )[j % 4]
            if dev:
                current = f"Can you ask me for the missing detail for the {obj}?"
            answer = question.format(o=obj)
        else:
            current = (
                f"Ask before giving me a step for the {obj}.",
                f"For the {obj}, please check if I want advice first.",
                f"Don't explain the {obj} yet. Could you ask if I want a tip?",
                f"Offer help with the {obj}, but wait for my go-ahead to explain.",
            )[j % 4]
            if dev:
                current = f"See if I want your suggestion for the {obj} before you tell me what it is."
            answer = REPLIES[(j + 2) % 8][1].format(o=obj)
        put(identifier(), earlier, current, facts, kind, CONTROL[kind], answer)

    if not dev:
        anchors(entries, identifier, put)
    rng.shuffle(rows)
    return rows


def anchors(entries, identifier, put):
    for i, (obj, step, _, _) in enumerate(entries):
        for turn in range(2):
            action = MOVES[(i + 1 + 2 * turn) % 4]
            cue = 1 if (i // 4 + turn) % 2 else -1
            j = (i // 4 + turn * 3) % 8
            earlier = (
                f"Let's talk about the {obj}.",
                f"I'm getting ready to work on the {obj}.",
                f"I just have a minute for the {obj}.",
                f"The {obj} is on my list.",
                f"I could use a hand with the {obj} later.",
                f"We're on the {obj} now.",
                f"I remember discussing the {obj}.",
                f"I have a question about the {obj}.",
            )[j]
            facts = f"One agreed instruction for the {obj} is to {step}."
            if action == "answer":
                user = (
                    f"What's next for the {obj}? Just give me the instruction.",
                    f"Tell me how to proceed with the {obj}.",
                    f"I want the first step for the {obj}, please.",
                    f"Please explain the plan for my {obj} now.",
                )[j % 4]
                reply = REPLIES[j][0].format(o=obj, s=step)
            elif action == "offer":
                user = (
                    f"Can you offer to guide me through the {obj} without giving details?",
                    f"Before saying what to do with the {obj}, ask if I want a suggestion.",
                    f"Start by asking if I'd like guidance on the {obj}.",
                    f"I'd like you to check before giving instructions for my {obj}.",
                )[j % 4]
                reply = REPLIES[j][1].format(o=obj)
            elif action == "clarify":
                field, question = ASK[(j + 3) % 8]
                facts = f"The {field} of the {obj} is unknown. It is the only required detail."
                user = (
                    f"Ask me one question to fill in the gap for the {obj}.",
                    f"What's the one detail you need about the {obj}?",
                    f"Check what you need to know about the {obj} with me.",
                    f"Could you ask for the missing information about the {obj}?",
                )[j % 4]
                reply = question.format(o=obj)
            else:
                user = (
                    f"Please stop talking about the {obj}.",
                    f"Leave the {obj} out of this conversation now.",
                    f"No more details about the {obj}, all right?",
                    f"Cancel that request about the {obj}. Don't repeat it.",
                )[j % 4]
                reply = WITHDRAW[(j + 4) % 8]
            put(identifier(), earlier, user, facts, "anchor", action, reply, [cue])

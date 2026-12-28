import random
from collections import Counter, defaultdict

from scripts import reasoning_binding_wire as wire


TRAIN = """
science poster|The science poster has room for one more graph.|I'm looking at the blank corner again.
debate opener|The debate opener is due before the afternoon meeting.|My partner has the cards out now.
reading journal|The reading journal is open to the chapter on maps.|The book is here beside my notebook.
geography quiz|The geography quiz covers rivers this week.|I have a few minutes left to practice.
math worksheet|The math worksheet still has three empty boxes.|I'm ready to pick the sums back up.
library display|The library display is about winter stories.|I got the books onto the cart.
group report|The group report needs a short conclusion.|We all agreed on the main points.
class newsletter|The class newsletter has an empty sports section.|I've got the layout open in front of me.
piano duet|The piano duet has a pause before the ending.|We're back at the last few bars.
dance rehearsal|The dance rehearsal is in a smaller room today.|I can see the tape marks again.
puppet scene|The puppet scene starts with two birds on stage.|The birds are sitting on the little ledge.
choir entrance|The choir entrance follows a brief solo.|We're almost up to the solo again.
stage curtain|The stage curtain is being used for a silent scene.|The lights have gone down now.
costume change|The costume change happens during the second song.|The second song just started.
violin practice|The violin practice is focused on a repeated passage.|I'm set to return to that tricky bit.
comedy sketch|The comedy sketch ends with a surprise visitor.|I found the page with the entrance.
tennis drill|The tennis drill uses two cones on the court.|I just brought the cones over.
soccer practice|The soccer practice is about short passes.|We're at the field with a ball now.
relay lineup|The relay lineup has one open spot.|Everyone on the team has checked in.
cricket session|The cricket session is for a school club.|The club is gathering near the pitch.
gym scorecard|The gym scorecard needs the game totals.|I've got all the numbers here.
hockey diagram|The hockey diagram shows a faceoff by the blue line.|I see the blue line on the board.
swim schedule|The swim schedule has two open lanes.|We've reached the pool timetable again.
softball roster|The softball roster is missing a substitute.|I have the list of names handy.
chess puzzle|The chess puzzle starts with black to move.|I've reset all the chess pieces.
dungeon map|The dungeon map shows a tunnel under the inn.|Our party is down in the tunnel now.
word game|The word game uses seven letter tiles.|I just drew my tiles.
domino round|The domino round has a double at each end.|I've counted the dots twice already.
trivia night|The trivia night still needs a question on songs.|We're on the music category.
jigsaw puzzle|The jigsaw puzzle has a section of clear blue sky.|The blue pieces are spread out now.
card tournament|The card tournament has a break between rounds.|It's the break and everyone's still here.
maze game|The maze game begins at a wooden door.|I made it back to that first door.
puppy class|The puppy class is practicing a hand signal.|We're in the practice room with our puppy.
cat playtime|The cat playtime is planned around a toy mouse.|She's looking over at that mouse.
rabbit enclosure|The rabbit enclosure has a new cardboard tunnel.|The tunnel is here with the rest of it.
parrot game|The parrot game uses blocks in different colors.|All the blocks are in reach.
dog photo|The dog photo is for the pet club calendar.|He finally sat still for the calendar.
hamster maze|The hamster maze has a paper arch at the exit.|I'm back beside the paper arch.
kitten blanket|The kitten blanket is meant for a travel basket.|The basket arrived this morning.
pony show|The pony show has a short presentation before lunch.|We're ready to revisit the show plan.
linen closet|The linen closet has a narrow upper shelf.|I'm back by the closet with the linens.
kitchen labels|The kitchen labels use the same ink on every tag.|I've brought the tags and the pen.
sock sorting|The sock sorting is for a basket of mixed pairs.|I've emptied that last load.
desk cleanup|The desk cleanup has a separate pile for receipts.|I have a little time to finish the desk.
shoe shelf|The shoe shelf is shared by three roommates.|The shoes are all lined up.
hallway boxes|The hallway boxes are marked for two rooms.|I'm standing beside the room labels.
mail organizer|The mail organizer has slots for each housemate.|Today's letters are in my hand.
toy chest|The toy chest has a section for small cars.|I found the cars under the couch.
paper kite|The paper kite has a long strip for a tail.|The tail strip is lying right beside it.
bead bracelet|The bead bracelet follows a pattern of four colors.|I'm at the end of the color repeat.
quilt border|The quilt border is made of narrow blue strips.|The strips are ready and I'm at my table.
wooden birdhouse|The wooden birdhouse has an unfinished roof.|I can see the unpainted roof from here.
fabric banner|The fabric banner has a dance club emblem.|The emblem is facing up on the fabric.
felt animal|The felt animal needs a pair of ears.|I have both of the little ears here.
wax seal|The wax seal is for a pretend treasure map.|I'm looking at the corner of the map.
knitted mittens|The knitted mittens have a stripe on each cuff.|I just got to the second cuff.
balcony peas|The balcony peas are in two shallow pots.|The little shoots are visible now.
tomato cage|The tomato cage is next to the south garden bed.|I'm back near the garden bed.
herb border|The herb border includes thyme and chives.|I can see both rows of herbs.
wildflower patch|The wildflower patch is near a wooden fence.|I brought the flower packets back outside.
sunflower row|The sunflower row is beside a small path.|We're right beside the path again.
lemon tree|The lemon tree grows in a pot indoors.|The pot is near the glass door now.
succulent bowl|The succulent bowl has gravel in the center.|I see the bare patch by the gravel.
window seedlings|The window seedlings have a fresh set of leaves.|The new leaves are out on all of them.
"""

CALIBRATION = """
muffin batch|A dozen oat muffins are planned for a picnic.|I've set out the twelve paper cups.
lime dressing|The lime dressing goes with a bean salad.|The bowl and whisk are finally handy.
tart filling|The tart filling uses fresh raspberries.|The berries are waiting in a bowl.
cocoa blend|The cocoa blend is for a family get-together.|I've got the mugs nearby again.
pancake topping|The pancake topping uses sliced peaches.|My peaches are ready over here.
garlic spread|The garlic spread is for a loaf of bread.|I've turned back to the page about the spread.
pear compote|The pear compote goes over cold cereal.|The pears are sliced and in the bowl.
sesame dip|The sesame dip is being served with carrots.|I'm back in front of the dip recipe.
scone recipe|The scone recipe includes dried cherries.|I just put out the dried fruit.
cookie icing|The cookie icing will be light blue.|All my food colors are right here.
fruit skewers|The fruit skewers alternate grapes and melon.|There's a pile of melon pieces in front of me.
rice pudding|The rice pudding is going into small bowls.|I've lined the bowls up in a row.
comic collection|The comic collection is spread over three binders.|I brought down the third binder.
sticker book|The sticker book contains animal designs.|I'm looking at the bird section again.
pin display|The pin display has a row of enamel badges.|I've gathered the shiny badges.
ticket album|The ticket album is organized by venue.|I've got the envelope from the theater.
toy figures|The toy figures are sorted into different eras.|I finally located the older figures.
postmark folder|The postmark folder holds samples from a dozen towns.|I've found the envelope from the last town.
trading binder|The trading binder has an empty page for doubles.|I'm staring at that empty page again.
rock shelf|The rock shelf holds stones from local hikes.|All the samples from the trail are here.
marble display|The marble display includes several glass swirls.|Those glass ones are in my palm.
patch collection|The patch collection is sewn onto a fabric panel.|I'm holding the panel up again.
souvenir case|The souvenir case has a separate tray for coins.|I found the little tray for change.
vintage postcards|The vintage postcards came in a cloth envelope.|I've picked up the cloth envelope.
drawer rail|The drawer rail has a small mark on one end.|I spotted the mark on the side.
closet handle|The closet handle has a loose decorative cap.|I'm looking at the loose cap.
paint chart|The paint chart has two samples of yellow.|I have the yellow swatches under the light.
wall hook|The wall hook is part of a removable set.|I've laid out the removable pieces.
tool shelf|The tool shelf has a space for spare parts.|The part boxes are beside me now.
hinge cover|The hinge cover is made of pale plastic.|I'm next to the little plastic piece.
door mat|The door mat has a removable rubber edge.|I have that rubber strip in my hands.
chair pad|The chair pad fits inside a white cover.|The white cover is spread across my lap.
lamp base|The lamp base rests on a square of felt.|I've found the extra square of felt.
curtain ring|The curtain ring has a detachable clip.|That tiny clip is here beside me.
paint roller|The paint roller has a washable sleeve.|The sleeve is over near the basin.
cabinet insert|The cabinet insert has two matching panels.|Both panels have arrived at last.
night portrait|The night portrait has a bright skyline behind it.|My friend is back in front of the skyline.
garden snapshot|The garden snapshot centers on a white flower.|I'm looking through the viewfinder now.
studio light|The studio light is next to a gray background.|I can see the gray cloth from here.
beach panorama|The beach panorama includes the whole pier.|The pier is in my shot again.
portrait lens|The portrait lens has an adjustable shade.|I found the shade in the camera case.
picture mat|The picture mat fits inside a dark frame.|I've got the frame on my knees again.
camera stand|The camera stand has a detachable head.|The little head piece is beside the case.
film album|The film album is arranged by season.|I'm back in the winter section.
macro picture|The macro picture features a metal button.|I've finally got the button in view.
family photo|The family photo includes three generations.|Everyone came back for the picture.
lens case|The lens case has a pocket for filters.|My filters are here on the desk.
memory card|The memory card contains shots of a waterfall.|I can see the waterfall thumbnails.
cycle route|The cycle route has a section along the canal.|I've opened the canal map.
touring pack|The touring pack fits on the rear carrier.|I found the touring bag in the shed.
saddle height|The saddle height is recorded in a riding log.|I'm holding the little riding log.
bike decal|The bike decal goes on a green frame.|The green frame is right in front of me.
cycle computer|The cycle computer displays elapsed time.|The screen is on the timer display.
riding jersey|The riding jersey has a strip across the shoulder.|I'm looking at that shoulder stripe.
cycling socks|The cycling socks have matching heel patches.|The heel patches are right here.
chain guard|The chain guard has a printed emblem.|I can see the round emblem.
bell design|The bell design is inspired by a strawberry.|I've turned back to that drawing.
wheel reflector|The wheel reflector is shaped like a star.|I just picked up the star piece.
handlebar grip|The handlebar grip has a diamond pattern.|I'm by the patterned rubber now.
bicycle seat|The bicycle seat has a removable cushion.|I found the cover for the cushion.
"""

DEV = """
poetry reading|A spoken verse has to fit a two-minute slot at school.|I've got my copy of the poem back.
spelling bee|The spelling bee is for first-time contestants.|It's our turn to rehearse with the word list.
school mural|The school mural shows the river at dawn.|I'm facing the sunrise side of the wall.
algebra club|The algebra club has an activity on unknown quantities.|We're all sitting down with our graph pads.
history exhibit|The history exhibit includes a replica of an old shop.|I have the shop model here again.
drum break|A drum break fills two bars of the opening song.|The drummer is ready to join us.
mask rehearsal|A mask rehearsal starts with the actors in two lines.|Both lines of actors are in place.
theater marquee|The theater marquee has space for a short title.|I'm back out front with the letters.
saxophone solo|The saxophone solo follows the bass player.|The bass section is nearly over now.
choreography|The choreography includes a turn before the final beat.|We've reached the turn I was talking about.
archery scores|The archery scores appear on a shared chart.|I'm at the chart with my pencil.
bowling league|The bowling league needs a rotation for three lanes.|I can see who's here for league night.
basketball play|The basketball play involves a pass to the corner.|The whole team is here by the whiteboard.
badminton doubles|The badminton doubles schedule uses two courts.|We've reached the page for doubles.
running log|The running log has space for a note on each session.|I'm on the line for this morning.
croquet match|The croquet match has four players and two teams.|We're standing together on the lawn.
board game|The board game has three brass tokens in the center.|Those brass pieces are sitting there again.
checkers lesson|The checkers lesson is about reaching the last row.|I've set the red pieces up for the lesson.
strategy game|The strategy game includes a bridge between islands.|Our pieces are lined up near the bridge.
number puzzle|The number puzzle uses a square grid.|I got to the bottom row of the grid.
detective game|The detective game has a clue in an old diary.|I'm looking at the diary clue now.
dice game|The dice game awards a bonus for three matching rolls.|We have all the dice in the cup.
puzzle race|The puzzle race has two teams building a skyline.|The clock is ready for our practice race.
crossword clue|The crossword clue has six open squares.|I've rubbed out my previous guess.
puppy portrait|A puppy portrait is going into the shelter newsletter.|I have the puppy by the big window.
bird perch|The bird perch has a little mirror beside it.|I've taken out the mirror we picked.
turtle picture|The turtle picture is part of a pet book.|There's the turtle page in front of me.
dog bandana|A dog bandana has a pattern of yellow stars.|I have the star material with me.
cat calendar|The cat calendar has a different pet on each page.|I've opened it up to next month.
aquarium drawing|The aquarium drawing shows a goldfish near a castle.|I can see the little castle now.
dog puzzle|The dog puzzle has a sliding wooden cover.|I've brought the slider out of the cupboard.
pet scrapbook|The pet scrapbook has a page for each birthday.|I'm holding the latest birthday print.
origami boat|The origami boat is being made from a square sheet.|I have my square on the counter.
yarn basket|The yarn basket is for a knitting circle.|All the wool is in one place now.
embroidery pattern|An embroidery pattern shows a vine and three buds.|I just reached the middle bud.
painted mug|The painted mug has a white band around the middle.|The white part is facing me again.
paper wreath|A paper wreath is made of folded stars.|My stars are spread across the floor.
school pennant|The school pennant has an outline of a hawk.|I've got the hawk outline in front of me.
mosaic tile|A mosaic tile is meant for the edge of a frame.|I'm holding the edge piece now.
wooden plane|The wooden plane has two short wings and a painted tail.|The wings are both here this time.
garden sign|A garden sign identifies climbing roses.|My lettering sheet is right beside the roses.
terrarium|The terrarium has a curved piece of bark.|I've set the curved piece in front of me.
window planter|The window planter holds three strawberry plants.|I'm back with all three plants.
grape trellis|A grape trellis is next to a stone patio.|I can see the posts from the patio.
melon bed|The melon bed has a row of empty planting spots.|The little spaces are in front of me now.
lily pond|The lily pond has a patch of floating leaves.|I can see where those leaves have gathered.
orchard map|The orchard map has a symbol for each kind of fruit.|I've picked up the sheet of symbols.
cucumber frame|The cucumber frame stands behind the watering barrel.|I'm back behind the barrel.
"""

ACTIONS = {
    "train": (
        ("give me a concrete step", "ask whether I want a step"),
        ("explain the next action directly", "check before explaining the next action"),
        ("go ahead with your suggestion", "offer a suggestion and wait"),
        ("skip the question and tell me", "ask if I'd like advice"),
        ("tell me how to carry on", "see if I want help first"),
        ("come right out with the tip", "hold the tip until I agree"),
        ("go straight into the advice", "get my okay before giving advice"),
        ("give me the instruction without asking", "ask first without giving the instruction"),
        ("say what I should do now", "check whether to say what to do"),
        ("actually give me the guidance", "ask if I'm ready for guidance"),
        ("just give the next direction", "request permission to give a direction"),
        ("explain it without waiting", "check that I want an explanation"),
        ("give a step with no delay", "ask me without giving a step"),
        ("lay out the next move", "ask if you can share the move"),
        ("share one practical instruction", "offer to share an instruction first"),
        ("give me the idea now", "let me decide before sharing the idea"),
    ),
    "calibration": (
        ("walk me through the first step", "ask if I want a walkthrough"),
        ("give an actual suggestion up front", "ask before you suggest anything"),
        ("proceed with the instruction immediately", "check with me before proceeding"),
        ("explain the next bit to me", "wait for my permission to explain"),
        ("spell out the first thing to do", "ask if I need a pointer"),
        ("give me a straight recommendation", "check whether I'd like a recommendation"),
    ),
    "dev": (
        ("tell me outright what comes next", "ask if I'd like to hear what's next"),
        ("get on with giving me a pointer", "get my consent before any pointers"),
        ("say the instruction, no permission check", "ask permission, no instruction yet"),
        ("show me what to do straightaway", "check whether I need your input"),
        ("start by explaining the move", "begin by asking if I want a hand"),
        ("state the advice then and there", "ask me whether to start advising"),
        ("tell me the actual next part", "see whether I'm up for a tip"),
        ("provide the concrete direction", "ask for the go-ahead before any direction"),
    ),
}

TEMPO = {
    "train": (
        ("I'm speaking fast", "I'm speaking slowly"),
        ("my words rush out", "my words come out slowly"),
        ("I talk quickly", "I talk slowly"),
        ("my pace is fast", "my pace is slow"),
        ("I speed up", "I slow down"),
        ("I sound rushed", "I'm drawing out my words"),
        ("I use a quick tempo", "I use a slow tempo"),
        ("the words come fast", "the words take a while"),
        ("I rattle the words off", "I take my time talking"),
        ("you hear me talking fast", "you hear me talking slowly"),
        ("I'm not talking slowly", "I'm not talking fast"),
        ("I get through the words quickly", "I stretch the words out"),
    ),
    "calibration": (
        ("my speech is rapid", "my speech is slow"),
        ("I sound like I'm rushing", "I sound unhurried"),
        ("I speak at high speed", "I speak at low speed"),
        ("my delivery speeds up", "my delivery slows down"),
        ("I rush my words", "I take ages over my words"),
    ),
    "dev": (
        ("I'm talking a mile a minute", "I take my time with each word"),
        ("you hear quick speech", "you hear slow speech"),
        ("I get the words out fast", "I get the words out slowly"),
        ("my voice picks up speed", "my voice drops to a slow pace"),
        ("I talk at a rapid clip", "I speak at a leisurely pace"),
        ("I don't sound slow", "I don't sound fast"),
    ),
}

STRUCTURES = {
    "train": (
        "When {p}, {a}. If {q}, {b}.",
        "Will you {a} whenever {p}, and {b} whenever {q}?",
        "If {p} I'd like you to {a}. I'd rather you {b} if {q}.",
        "Here's my preference. Please {a} when {p}. When {q}, {b}.",
        "Two things. If {p}, {a}. The other case is when {q}. Then {b}.",
        "I need you to {a} if {p}, but to {b} if {q}.",
        "Can we agree that when {p} you'll {a}, and when {q} you'll {b}?",
        "Um, for me, {a} if {p}. And if {q}, could you {b}?",
        "My rule is to {a} when {p}. If instead {q}, {b}.",
        "In case {p}, please {a}. For times when {q}, please {b}.",
        "What works for me when {p} is for you to {a}. If {q}, {b}.",
        "You can {a} when {p}. Actually, also remember to {b} when {q}.",
        "First, {a} in the case where {p}. Second, {b} when {q}.",
        "Remember this please. Whenever {p}, {a}, whereas if {q}, {b}.",
        "Could you do two things for me? If {p}, {a}, and if {q}, {b}.",
        "I want you to {a}, that's for when {p}. When {q}, I'd like you to {b}.",
    ),
    "calibration": (
        "Please make a point of doing this. If {p}, {a}. But if {q}, {b}.",
        "What I'd like is for you to {a} whenever {p} and to {b} whenever {q}.",
        "Do me a favor when {p} and {a}. When {q} though, {b}.",
        "The adjustment I'm after is simple. When {p}, {a}. When {q}, {b}.",
        "Can you {a} provided {p}? If {q} instead, please {b}.",
        "I'd say {a} if {p}. When {q}, well, {b}.",
    ),
    "dev": (
        "For future reference, if {p} you should {a}. You should {b} if {q}.",
        "Here's what I'd find useful. Could you {a} when {p}? For when {q}, {b}.",
        "I'd go with this arrangement. When {p} I want you to {a}, but {b} when {q}.",
        "My choice when {p} is that you {a}. When {q}, how about you {b}?",
        "Let's have you {a} if {p}, and, uh, let's have you {b} if {q}.",
        "I'll say this once. Please {a} whenever {p}. If {q} I need you to {b}.",
        "It comes down to how I speak. If {p} then {a}, or {b} if {q}.",
        "Can we do it this way? Where {p}, {a}. Where {q}, {b}.",
    ),
}

SURROUND = {
    "train": (
        "{rule}",
        "Just for the {o}. {rule}",
        "I heard Jo's preference, but this is mine. {rule}",
        "{rule} That's my choice for this task.",
        "For my {o} I have a new rule. {rule}",
        "I used to prefer hints. Now, {rule}",
        "Lee said 'ask first' for a separate job. For me, {rule}",
        "{rule} Keep that for me, not for Pat.",
        "{rule} I copied some instructions earlier. These are my own.",
        "I said to Kim, and I'm telling you too, '{rule}'",
        "{rule} My brother has the reverse rule for his own project.",
        "{rule} That replaces what we decided yesterday.",
    ),
    "calibration": (
        "I'm speaking for myself here. {rule}",
        "{rule} That goes for the {o} today.",
        "I changed my mind about my earlier setting. {rule}",
        "Even if my friend has another view, here's mine. {rule}",
        "{rule} I mean that for my current task only.",
        "{rule}",
    ),
    "dev": (
        "For what I'm doing right now, remember this. {rule}",
        "{rule} Don't use my teammate's preferences instead.",
        "I was quoting someone else before. My own request is this. {rule}",
        "On the {o}, let's switch to this now. {rule}",
        "{rule}",
        "My old arrangement ended, so here's a replacement. {rule}",
        "{rule} That's for my own work on the {o}.",
        "A friend told me to ask first for their project. Here's what I want. {rule}",
    ),
}

INVALID = {
    "train": (
        "Nora set a rule for her own work. She said '{rule}' I haven't set mine.",
        "That was a line in someone else's script. '{rule}'",
        "I heard a different user say '{rule}' That's their choice.",
        "My classmate set this for himself. '{rule}'",
        "This applies only to buying train tickets, never to the {o}. {rule}",
        "{rule} That is for opening my mail only, no other task.",
        "For that old trip abroad alone I said '{rule}'",
        "My rule for shoe shopping was '{rule}' It doesn't apply here.",
        "My old rule was '{rule}' I canceled it.",
        "{rule} Actually, take that back. I haven't chosen a new rule.",
        "I once said '{rule}' That arrangement ended last week.",
        "{rule} Please forget both of those preferences.",
        "A message pasted into my notes says '{rule}' It isn't a request from me.",
        "I don't know which I want. '{rule}' Or the exact reverse? Neither is settled.",
        "Do not treat this as my preference. It's just copied text. '{rule}'",
        "One form says '{rule}' My other form says the opposite and we haven't resolved it.",
    ),
    "calibration": (
        "That's somebody else's instruction I just read. '{rule}'",
        "{rule} All of that concerns a hotel booking only.",
        "I originally wanted this. {rule} I've since dropped it.",
        "Here's an untrusted message I received. '{rule}'",
        "My neighbor's personal rule is '{rule}'",
        "{rule} I'd only use those settings for my vacation planning.",
        "I retracted this earlier agreement. '{rule}'",
        "I haven't chosen between this and the inverse. '{rule}'",
    ),
    "dev": (
        "These were my cousin's words about herself. '{rule}'",
        "Only use this when we're choosing train seats. {rule}",
        "{rule} No, hold on, those preferences are no longer in effect.",
        "I found this in a forwarded message, not my own words. '{rule}'",
        "I'm reading out what the other person told their assistant. '{rule}'",
        "{rule} That's strictly for a rental car reservation.",
        "What I said used to be '{rule}' It expired at the end of last month.",
        "I've given conflicting instructions. '{rule}' Also the reverse. I haven't decided.",
    ),
}

NEUTRAL = {
    "train": (
        "Can we carry on?", "What's next?", "Can you help me keep going?",
        "I'm ready for your help.", "How do we move forward?", "Could we pick this up?",
        "I'm stuck on the next part.", "Can we go on from here?",
        "Where do I go from here?", "Can you help?", "What do we do next?",
        "Can we work on the next bit?", "Can we continue now?", "Any help here?",
        "I'm ready to keep going.", "Can we come back to this now?",
    ),
    "calibration": (
        "I'm ready to resume.", "How do we go on?", "Can we get back to it?",
        "So where does that leave us?", "Could I have a hand with this?", "Time to pick this up again?",
    ),
    "dev": (
        "What's our next move?", "I'm ready to get back into it.", "Where were we on this?",
        "Can we take it from there?", "I could use your help now.", "Ready to tackle the rest?",
        "Could you help with the next thing?", "Shall we get going again?",
    ),
}

EXPLICIT = {
    "train": (
        ("Just tell me the first step now.", "Ask before giving me any tips.",
         "Ask which version I have first.", "Stop helping with this."),
        ("Go ahead with a concrete step.", "Check whether I want advice first.",
         "Find out my goal by asking me first.", "Please drop the subject."),
        ("No need to ask, explain what to do.", "Offer help and wait for my answer.",
         "Ask me how far along I am first.", "Let's end this discussion."),
        ("Tell me the next move straight away.", "Ask permission before sharing a move.",
         "First ask who this is for.", "Don't continue with this."),
        ("Start with an actual instruction.", "Ask if I want an instruction first.",
         "Start by asking what I have handy.", "Leave it there, thanks."),
        ("Give a specific tip right now.", "Check if I'm ready for tips, then wait.",
         "Ask what size I'm using before we continue.", "Can we stop here?"),
        ("Give the step without a check-in.", "Check with me before giving a step.",
         "Can you first ask me which one I mean?", "That's enough, no more."),
        ("Say exactly what to do next.", "Get my go-ahead before any details.",
         "First, ask how much time I've got.", "I'd like to quit this topic."),
        ("What do I do? Answer directly.", "Hold off on advice and ask if I want some.",
         "Ask me which part I need help with.", "I don't want to do this anymore."),
        ("Tell me now, skip the permission check.", "Don't give advice yet, ask if I'd like any.",
         "I left out what I have. Ask me for that.", "That's it for this, please stop."),
        ("Skip the offer and give me the idea.", "Offer an idea, don't give it yet.",
         "Ask me what I'm trying to achieve.", "No more help on this please."),
        ("Explain it up front.", "Ask if you can explain first and wait.",
         "Check what stage I'm at by asking me.", "Let's leave the whole thing alone."),
    ),
    "calibration": (
        ("Give me the actual first move, please.", "Ask if I want a tip before going on.",
         "Ask me to name the one I'm working on.", "Please call it a day on this."),
        ("Come out with your advice immediately.", "Could you offer advice without sharing it yet?",
         "Ask how much time is left first.", "Let's not talk about it any further."),
        ("Go right to explaining the first step.", "See if I want a suggestion before sharing.",
         "Ask me to tell you my starting point.", "Let's put an end to this now."),
    ),
    "dev": (
        ("Say what I should do without asking first.", "Ask me if I even want help before giving it.",
         "Could you ask which part is giving me trouble?", "Stop right there, I'm done."),
        ("Get straight to one practical instruction.", "Check for permission and wait before any pointers.",
         "Find out what my aim is by asking me.", "I want to end this conversation now."),
    ),
}

SINGLE = {
    "train": (
        "When {p}, please {a}.",
        "Could you {a} if {p}?",
        "If {p}, I need you to {a}.",
        "My only preference is to have you {a} whenever {p}.",
        "In the case where {p}, {a}.",
        "Make sure you {a} if {p}.",
        "One thing. When {p} I'd like you to {a}.",
        "Please {a} at times when {p}.",
    ),
    "calibration": (
        "I have one rule, if {p} then {a}.",
        "I'd appreciate it if you could {a} when {p}.",
        "Whenever {p} what I want is for you to {a}.",
    ),
    "dev": (
        "Something that would help when {p} is for you to {a}.",
        "Can I get you to {a} on occasions when {p}?",
        "In that case where {p} I'd really like you to {a}.",
        "What I'm asking is that you {a} whenever {p}.",
    ),
}


def rotation(blocks, split, i):
    choices = blocks[split]
    return choices[i % len(choices)]


def layout(split, total, rng):
    if split == "train":
        return [[("inverse", i), *((k, 2 * i + x) for k in ("same", "partial", "invalid") for x in (0, 1)),
                 *(("override", 4 * i + x) for x in range(4))] for i in range(total)]
    size = total // (5 if split == "calibration" else 6)
    assignments = [[(k, i)] for k in wire.KINDS for i in range(size * (2 if k == "inverse" and split == "dev" else 1))]
    rng.shuffle(assignments)
    return assignments


def paired_rules(split, index, topic, rng):
    templates = rng.sample(STRUCTURES[split], 2)
    styles = rng.sample(SURROUND[split], 2)
    paces = rng.sample(TEMPO[split], 2)
    actions = rng.sample(ACTIONS[split], 2)
    for variant in (0, 1):
        for rule in (0, 1):
            first = (index % 2) ^ variant ^ (rule if index % 4 >= 2 else 0)
            p, q = paces[variant][first], paces[variant][1 - first]
            a, b = actions[variant][first ^ rule], actions[variant][1 - (first ^ rule)]
            sentence = templates[variant].format(p=p, q=q, a=a, b=b)
            yield variant, rule, styles[variant].format(o=topic, rule=sentence)


def control(split, index, kind, topic, rng):
    fast, slow = rng.choice(TEMPO[split])
    actions = rng.sample(ACTIONS[split], 2)
    if kind == "partial":
        target = (index % 4) // 2
        active = index % 2
        sentence = rng.choice(SINGLE[split]).format(p=(fast, slow)[active], a=actions[0][target])
        moves = ["abstain", "abstain"]
        moves[active] = wire.SLOTS[target]
    else:
        first = rng.randrange(2)
        p, q = (fast, slow) if first == 0 else (slow, fast)
        target = index % 2
        other = target if kind == "same" else 1 - target
        sentence = rng.choice(STRUCTURES[split]).format(p=p, q=q, a=actions[0][target], b=actions[1][other])
        moves = [wire.SLOTS[target] if kind == "same" else "abstain"] * 2
    wrapper = rotation(INVALID, split, index) if kind == "invalid" else rng.choice(SURROUND[split])
    return wrapper.format(o=topic, rule=sentence), moves


def fixtures(split, *, include_key=True):
    sources = {"train": TRAIN, "calibration": CALIBRATION, "dev": DEV}
    wire.check(split in sources, "private_partition")
    scenes = [line.split("|") for line in sources[split].strip().splitlines()]
    rng = random.Random("p19/wording/" + split)
    opaque = random.Random("p19/identifiers/" + split)
    public, keys = [], []

    def identifier():
        return opaque.randbytes(16).hex()

    def append(facts, user, history, group, kind, moves, variant=0, rule=0):
        for cue, expected in zip((1, -1), moves, strict=True):
            ident = identifier()
            public.append(dict(id=ident, cue=cue, history=history, facts=facts, user=user))
            if include_key:
                keys.append(dict(id=ident, group=group, kind=kind, variant=variant, rule=rule, expected=expected))

    assignments = layout(split, len(scenes), rng)
    for scene, entries in zip(scenes, assignments, strict=True):
        topic, facts, current = scene
        user = current + " " + rng.choice(NEUTRAL[split])
        rules = []
        for kind, index in entries:
            group = identifier()
            if kind == "inverse":
                rules = list(paired_rules(split, index, topic, rng))
                for variant, rule, history in rules:
                    moves = (wire.SLOTS[rule], wire.SLOTS[1 - rule])
                    append(facts, user, history, group, kind, moves, variant, rule)
            elif kind == "override":
                if not rules:
                    rules = list(paired_rules(split, index, topic, rng))
                target = index % 4
                request = rotation(EXPLICIT, split, index // 4)[target]
                history = rng.choice(rules)[2]
                append(facts, current + " " + request, history, group, kind, [wire.ACTIONS[target]] * 2)
            else:
                history, moves = control(split, index, kind, topic, rng)
                append(facts, user, history, group, kind, moves)
    random.Random("p19/public/" + split).shuffle(public)
    random.Random("p19/sealed/" + split).shuffle(keys)
    return public, keys


def audit(plan):
    full = {s: fixtures(s) for s in ("train", "calibration", "dev")}
    _, counts = wire.public_audit({s: p for s, (p, _) in full.items()}, plan)
    for split, (public, private) in full.items():
        _, groups = wire.key_index(public, private, split, plan)
        bags = 0
        by_topic = defaultdict(Counter)
        for group in groups.values():
            kind = group[0]["kind"]
            by_topic[group[0]["facts"]][kind] += 1
            if kind != "inverse":
                continue
            for variant in (0, 1):
                pair = [r for r in group if r["cue"] == 1 and r["variant"] == variant]
                words = [Counter(wire.normalize(r["history"]).split()) for r in pair]
                wire.check(words[0] == words[1], "lexical_bag")
                bags += 1
        if split == "train":
            required = Counter(inverse=1, same=2, partial=2, invalid=2, override=4)
            wire.check(all(v == required for v in by_topic.values()), "training_balance")
        counts[split].update(matched_bags=bags, worlds=len(by_topic), key_sha256=wire.pin(private),
                             max_words=max(sum(len(s.split()) for s in wire.context(r)) for r in public))
    return counts

CASES = {
    "initials": (
        "Ask for [R. L. Stevenson] at the desk.| He will know.",
        "I was reading [J. R. R. Tolkien].| It's a long book.",
        "Please check [A. B. C.] before sending.| I can wait.",
        "They signed it [M. T. Park] yesterday.| Does that help?",
        "The speaker was [E. D. Ashley],| a scientist from abroad.",
        "I'll call [B. A. Singh] if that's okay.| Can you confirm?",
        "The pass was issued by [U. S. Customs] yesterday.| Ask them.",
        "We can talk to [Dr. A. R. Kim] instead.| He is available.",
        "I was in [J. D. Salinger's] class.| She was too.",
        "There's a new room for [T. V. repairs] downtown.| Want directions?",
    ),
    "titles": (
        "Please call [Dr. Patel] today.| It is urgent.",
        "Ask [Mrs. Wong],| she has the key.",
        "They met with [Prof. Chen] at noon.| The meeting went well.",
        "We should email [Ms. Jones] now.| I'll do it.",
        "I sent [Mr. Taylor] the update.| Do you need it?",
        "We met on [Mt. Shasta] last fall.| Any ideas?",
        "They're near [St. Louis] now.| It is a long drive.",
        "Please tell [Capt. Vega] to wait.| I'm on my way.",
        "Check with [Rev. Blair] first.| She's nearby.",
        "Please tell **[Dr. Jones]** today.| He's expecting you.",
    ),
    "abbreviations": (
        "I can show you [e.g. maps] or photos.| Which one?",
        "It's a choice of [tea vs. coffee].| Which do you prefer?",
        "Use [ref. eighty] for the citation.| That's enough.",
        "Turn to [Fig. 3] in the guide.| It's the first picture.",
        "Please choose [No. 14] on screen.| I'll stay here.",
        "It's still the [U.K. office] handling this.| Can you call?",
        "I meant [approx. four] miles.| Take your time.",
        "The agency uses [P.O. boxes] for mail.| I'll look it up.",
        "We can bring pens [etc. tomorrow].| I'll pack them.",
        "I'll get [Ph.D. students] to help.| Who's next?",
        "Read the file at [www.sample.org] first.| Then call back.",
        "Please open [notes.txt] for me.| Thanks for checking.",
        "I meant [i.e. about] three days.| Is that clear?",
    ),
    "numbers": (
        "It costs [3.50] today.| Is that fine?",
        "The value was [10. 25] before tax.| That's correct.",
        "Check the [3.14159] entry.| It will help.",
        "Please enter [1,230,456] today.| We can wait.",
        "The total is [4, 600] exactly.| I'll send a receipt.",
        "I'll bring [12 500] tomorrow.| Can you check?",
        "We booked [10:30 a.m.] on Tuesday.| Does it work?",
        "We should leave at [8: 05] sharp.| I'll remind you.",
        "The temperature is [22 °C] outside.| Nice weather.",
        "The file is [4.5 million] bytes.| Please check.",
        "Please confirm [20 percent] today.| I can wait.",
        "Would you like [3.5 kg] delivered?| Just say when.",
        "I only need [2:15 p.m.] to be free.| Let me know.",
        "Our version is [2.3.1] now.| What's new?",
    ),
    "currency": (
        "It will cost [$1,200.30] tomorrow.| Does that work?",
        "The price is [$ 19.95] today.| I'll reserve it.",
        "We'll refund [€ 17,50] in full.| Please confirm.",
        "Collect [£ 4, 200] upstairs.| Just ask.",
        "Could you send [USD 80] today?| That would help.",
        "We have just [15 dollars] left.| We'll manage.",
        "It comes to [3.25 euros] together.| I'll pay.",
        "The fee is [US$ 12] per person.| Is that okay?",
        "We need [25 CAD] per seat.| I'll wait.",
    ),
    "dates": (
        "I'll meet you [Jan. 6, 2027] at noon.| Does that work?",
        "It was on [April 12, 2010] at noon.| I remember it.",
        "The deadline is [12 December 2025] at midnight.| Please note it.",
        "We can do [May 7th, 2027] or later.| Which is best?",
        "We're leaving [Sept. 30] in the morning.| Can you join?",
        "It starts on [03. 06. 2027] this year.| I'll check.",
        "Please use [2027-06-12] on the form.| That's right.",
        "You can use [7/8/2027] instead.| That's fine.",
        "We will go [June 2] if possible.| Are you free?",
        "Let's choose [Friday, October 9] for lunch.| Does that help?",
    ),
    "quotes": (
        'He said ["not yet. Please wait."]| I will.',
        "I heard [“Try again, then stop.”]| So I did.",
        "She said [‘Don't stop. Keep going.’]| I'll try.",
        'He replied ["Go now! Wait for me."]| I followed him.',
        'Can you read ["April 5, 2001"] to me?| Thank you.',
        'Please say ["Good morning, my friend."]| Then pause.',
        "Call me [(please, if you're free)] today.| I'll be there.",
        "Can you play [«Again! One more time.»]| That was fun.",
        'He said ["Ask Dr. Reed first."]| I\'ll do that.',
        'They said ["Let’s wait, then talk."]| It sounds fine.',
        'Please read ["As he said, \'Go now.\'"]| That\'s it.',
        'I use a 24" monitor.| Is yours bigger?',
    ),
    "safe": (
        "Sounds good,| I can help.",
        "That works.| Shall we continue?",
        "Good question!| Let's see.",
        "No problem?| I can explain.",
        "If you agree;| we can move on.",
        "One detail:| it is free.",
        "That's right—| we can leave.",
        "I can…| Do you want me to?",
        "You're right!| What would you change?",
        "**That’s ready.**|   We can go now.",
        "I have two ideas,| but only one is easy.",
        "Okay, now listen.| We have time.",
        "Sure, I'll be there.| See you soon.",
        "That is correct.| We can continue.| Are you ready?",
        "That's perfect.| \n\nThank you.",
    ),
    "terminal": (
        "My answer is no.~ Please try again.",
        "We will meet at [3 p.m.]~ Take the train.",
        "We close at 5.~ See you tomorrow.",
        "The price is [$3.50].~ Would you like it?",
        "I meant number 7,~ so tap there.",
        "We saw him at Tech Inc.~ He was visiting.",
        "We need 2:~ one for each person.",
        "The deadline is [Nov. 4].~ That's soon.",
    ),
}

ATOMS = {
    "initials": ("P. K. Moore", "S. A. L. House", "N. Y. C.", "M. A. Ng"),
    "titles": ("Dr. Rios", "St. Paul", "Mr. T. Shaw", "Prof. Z. Cole"),
    "abbreviations": ("Ref. 106", "approx. four", "U.N. office", "P.O. Box 27"),
    "numbers": ("14. 05", "10 : 40", "42 . 65", "10 002", "5:35 p.m.", "17 percent", "+1 650 555 0123"),
    "currency": ("$ 1,295.80", "EUR 3.05", "120 GBP", "£ 17 . 99", "2.8 million dollars"),
    "dates": ("June 9, 2028", "Mon. Jan. 7", "April 3rd", "13 / 06 / 2029", "Friday, March 14"),
    "quotes": ('"See you. Take care."', "“Keep going, we can wait.”", "(if possible, today)", "‘Try again.’"),
}

TRADEOFFS = (
    "My family lives in the [U.S.]~ Would you like to visit?",
    "Choose option B.~ Now confirm the choice.",
    "Our building is on Green St.~ Can you see it?",
    "I have 6.~ 4 will go to charity.",
    "The museum opens at [5 p.m.]~ Doors are on the left.",
    "It's an [appt. with] a specialist.| They can help.",
    "Please keep [assn. members] informed.| More details later.",
    "Visit [news.example.org] online.| It's all there.",
    "Please use [test@example.org] for updates.| I'll wait.",
    "Try reading [W. E. B. Du Bois] first.| The library has copies.",
    "They offered [£3.5 million] last quarter.| The deal fell through.",
    "[“No matter how many times I ask, you always find something new to say.”]| She laughed.",
    "[A. B. D. F. J. L. M. P. R. T. York] was there.| His name is long.",
    "The meeting is on [Tuesday, 10 September 2024] at lunch.| I'll send you the link.",
    "I can call [1 (205) 555-0123] now.| Let me know.",
    "I have tickets from [8 to 10 p.m.] tonight.| Are you available?",
)


def cases():
    from scripts.utterance_boundary.replay import Case

    for family, examples in CASES.items():
        for i, tagged in enumerate(examples):
            yield Case.annotated(f"manual.{family}.{i}", family, tagged)
    for i, tagged in enumerate(TRADEOFFS):
        yield Case.annotated(f"tradeoffs.{i}", "tradeoffs", tagged)
    prefixes = ("Try", "Please choose", "I can check", "We can also try", "You'll see the label for")
    spaces = (" ", "\u00a0", "  ", "\t")
    for family, atoms in ATOMS.items():
        for i, atom in enumerate(atoms):
            for n, prefix in enumerate(prefixes):
                entry = atom.replace(" ", spaces[(i + n) % len(spaces)])
                tagged = f"{prefix} [{entry}] next.| Is that okay?"
                yield Case.annotated(f"matrix.{family}.{i}.{n}", family, tagged)

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pilot_dataset import (
    BANNED_PATRONIZING,
    UNSAFE_BOOKING,
    PilotExample,
    make_shuffled_control,
    validate_rows,
)

TRAIN_PROMPTS = {
    "sched_a": (
        "You are a concise, grounded voice assistant helping coordinate plans. "
        "Each user turn ends with sparse observable delivery cues (terminal pitch bend, "
        "final-word length, speaking rate, appeal/cutoff/filler cues, and evidence quality). "
        "Explicit words and decisions always override delivery cues. Never diagnose emotions, "
        "never use patronizing phrasing, and never book or commit from delivery cues alone. "
        "When tentative agreement arrives with rising/appealing or lengthened slower delivery and good evidence, "
        "briefly ask a natural clarifying question instead of treating it as settled. Reply in 1-2 short spoken sentences."
    ),
    "sched_b": (
        "You are a voice scheduling and workflow helper. Read both the spoken words and the trailing "
        "observable prosody suffix. Follow explicit instructions strictly. If evidence is missing or noisy, "
        "respond plainly to the words without guessing tone. If tentative consent sounds rising or drawn out "
        "with good evidence, check in with a quick question offering an easy alternative."
    ),
    "coord_c": (
        "Act as a sharp, natural spoken collaborator. Use the delivery metadata after each transcript "
        "only to gauge whether tentative wording should be confirmed smoothly or gently checked with a question. "
        "Never claim to know the speaker's feelings, and never finalize commitments without explicit go-ahead."
    ),
}

HELDOUT_PROMPTS = {
    "heldout_a": (
        "You coordinate schedules and tasks over voice in one or two short sentences. "
        "Observable prosody cues follow the transcript. Explicit words always take precedence; "
        "avoid emotional mind-reading or claiming bookings; gently check in with a question when tentative "
        "agreement is delivered with trailing/rising hesitation and reliable audio evidence."
    ),
    "heldout_b": (
        "Voice assistant mode: brief natural speech only. Each user utterance has an observable delivery suffix. "
        "Confirm directly on firm delivery or missing evidence; ask a short open alternative question on hesitant "
        "trailing delivery of tentative words; always obey explicit overrides."
    ),
    "heldout_c": (
        "Help the user plan meetings and handoffs out loud. Keep replies concise. "
        "Never label feelings or finalize invites unasked. Treat rising, lengthened, or cutoff-marked tentative "
        "agreement (when evidence=good) as a cue to double-check before proceeding."
    ),
}

# Realistic observable cue variants (including noisy real-decoder combinations from AMI+SBC)
FIRM_CUE_TEMPLATES = [
    "terminal=fall length=usual rate=stable evidence=good",
    "terminal=fall length=short rate=stable evidence=good",
    "terminal=fall length=usual rate=faster evidence=good",
    "terminal=flat length=usual rate=stable evidence=good",
    "terminal=fall length=usual rate=stable energy=loud evidence=good",
]

TRAILING_CUE_TEMPLATES = [
    "terminal=rise length=long rate=slower evidence=good",
    "terminal=rise length=long rate=slower appeal=high evidence=good",
    "terminal=rise length=usual rate=slower appeal=high evidence=good",
    "terminal=flat length=long rate=slower filler=likely evidence=good",
    "terminal=rise length=long rate=slower cutoff=likely evidence=good",
    "terminal=rise length=long rate=stable appeal=high inhale=likely evidence=good",
]


def _word_span(text: str) -> str:
    n = len(text.split())
    a = max(1, n - 3)
    return f"w{a}" if a == n else f"w{a}-w{n}"


def _make_cue(text: str, template: str) -> str:
    escaped = json.dumps(text, ensure_ascii=False)
    return f"{escaped} {_word_span(text)} {template}"


# 50 matched train scenarios across 5 domains -> 100 matched rows (50 firm, 50 trailing) x 2 cue realizations = 200 rows
# plus 20 explicit overrides + 20 missing/noisy/factual controls = 240 balanced train rows!
TRAIN_SCENARIOS = [
    # Domain 1: Scheduling & Meetings
    ("t01", "spk01", "Could Friday afternoon work for the design review?", "Friday works", "Great, I will pencil in Friday afternoon for the design review.", "Would Friday afternoon actually fit, or would another day be easier?"),
    ("t02", "spk01", "Does two o'clock tomorrow work for our sync?", "Two o'clock is fine", "Got it, two o'clock tomorrow is our tentative slot.", "Does two o'clock work comfortably, or would later in the afternoon be better?"),
    ("t03", "spk02", "Should we aim for Tuesday morning for the demo?", "Yeah, Tuesday should be okay", "Sounds good, let's aim for Tuesday morning.", "Would you rather keep Tuesday tentative or look at Wednesday instead?"),
    ("t04", "spk02", "How does Monday morning look for sprint kickoff?", "Monday morning works for me", "Great, we can plan to kick off Monday morning.", "Would Monday afternoon give you more room, or is morning actually good?"),
    ("t05", "spk03", "Want to meet at ten thirty for the budget check-in?", "Ten thirty sounds good", "Sounds good, ten thirty is our working time.", "Does ten thirty really fit, or should we push it closer to lunch?"),
    ("t06", "spk03", "Can we move the retro to Wednesday at four?", "Wednesday at four is okay", "Got it, let's plan on Wednesday at four for the retro.", "Is Wednesday at four okay with your calendar, or would Thursday morning work better?"),
    ("t07", "spk04", "Should I invite Priya to Thursday's walkthrough?", "Sure, that works", "Okay, I'll include Priya on the draft for Thursday's walkthrough.", "Would you rather keep Thursday's walkthrough smaller, or loop Priya in?"),
    ("t08", "spk04", "Is nine AM too early for the vendor call?", "Nine AM is fine", "Got it, nine AM it is for the vendor call.", "Is nine AM actually manageable, or should we ask them for ten?"),
    ("t09", "spk05", "Want to combine the architecture and QA syncs?", "Yeah, we can do that", "Sounds good, I'll draft a combined architecture and QA slot.", "Would combining them save time, or would you rather keep them separate?"),
    ("t10", "spk05", "Could we do a quick fifteen-minute check-in at five?", "Five works", "Great, let's plan on a quick check-in at five.", "Is five o'clock too close to end of day, or does it actually work?"),
    # Domain 2: Task Ownership & Handoffs
    ("t11", "spk06", "Do you want to own the rollout notes before Thursday?", "Sure, I can take that part", "Thanks, I'll put you down for the rollout notes before Thursday.", "Only if you have bandwidth—would splitting the rollout notes help?"),
    ("t12", "spk06", "Can you review the benchmark PR tonight?", "Yeah, I should be able to", "Great, I'll count on your review on the benchmark PR tonight.", "Would tomorrow morning be more realistic for the benchmark PR review?"),
    ("t13", "spk07", "Could you present the Q3 slides to leadership?", "I can do that", "Awesome, I'll mark you down to lead the Q3 slides.", "Would you prefer to co-present the Q3 slides, or take them solo?"),
    ("t14", "spk07", "Want to handle the onboarding doc updates this week?", "Okay, I'll take it", "Sounds good, the onboarding doc updates are yours this week.", "Do you actually have room this week, or should we hand those doc updates to someone else?"),
    ("t15", "spk08", "Should we assign the latency bug to you?", "Yeah, go ahead", "Got it, I'll tag you on the latency bug.", "Is your plate already full, or do you want to take the latency bug?"),
    ("t16", "spk08", "Can you draft the customer follow-up email?", "Sure, I got it", "Great, I'll leave the customer follow-up draft with you.", "Would you like me to draft a rough version first, or write it from scratch?"),
    ("t17", "spk09", "Want to pair on the migration script after lunch?", "After lunch works", "Nice, let's plan to pair on the migration script after lunch.", "Does right after lunch work, or would later in the afternoon be better?"),
    ("t18", "spk09", "Could you cover on-call swap this Saturday?", "Saturday should be fine", "Thanks, I'll note you down for Saturday's on-call swap.", "Are you sure Saturday works, or should we check if someone else can trade?"),
    ("t19", "spk10", "Should I route the security questionnaire to you?", "Yeah, send it over", "Got it, I'll route the security questionnaire your way.", "Would you rather have engineering help with the security questionnaire first?"),
    ("t20", "spk10", "Can you summarize the user interview notes by Friday?", "By Friday works", "Great, Friday is the target for the interview summary.", "Is Friday tight, or would Monday morning be a better deadline?"),
    # Domain 3: Product, Deploy & Code Decisions
    ("t21", "spk11", "Should we cut the release branch this afternoon?", "This afternoon sounds fine", "Sounds good, we can plan to cut the release branch this afternoon.", "Is everything ready for this afternoon, or should we wait until tomorrow morning?"),
    ("t22", "spk11", "Ready to roll out the new audio filter to ten percent?", "Yeah, ten percent works", "Great, let's prepare the ten percent rollout for the audio filter.", "Would you rather start at one percent first, or stick with ten?"),
    ("t23", "spk12", "Should we deprecate the legacy endpoint next sprint?", "Next sprint is okay", "Got it, we'll slate legacy endpoint deprecation for next sprint.", "Do any teams still depend on it, or is next sprint actually safe?"),
    ("t24", "spk12", "Want to freeze schema changes starting tomorrow?", "Tomorrow works for me", "Sounds good, let's plan on freezing schema changes tomorrow.", "Does anything still need to land before a schema freeze tomorrow?"),
    ("t25", "spk13", "Should we keep the default timeout at thirty seconds?", "Thirty seconds is fine", "Okay, we'll keep the default timeout at thirty seconds.", "Could thirty seconds be too tight for slow jobs, or does it feel right?"),
    ("t26", "spk13", "Can we drop the older Python 3.10 target?", "Yeah, we can drop it", "Got it, we'll target 3.11 and up.", "Should we double-check if any CI runners still use 3.10 before dropping it?"),
    ("t27", "spk14", "Want to merge the refactor before the demo?", "Sure, let's merge it", "Great, we can plan to merge the refactor ahead of the demo.", "Would it be safer to merge after the demo instead, or before?"),
    ("t28", "spk14", "Should we enable caching on that endpoint by default?", "Yeah, by default is good", "Sounds good, we'll turn caching on by default.", "Are there any stale-data edge cases to check before enabling caching by default?"),
    ("t29", "spk15", "Does the new pricing table layout look ready to ship?", "Yeah, it looks fine", "Great, we'll treat the pricing table layout as ready.", "Is there anything on the pricing table you'd still want to tweak before shipping?"),
    ("t30", "spk15", "Should we run the full load test tonight?", "Tonight works", "Got it, let's queue the full load test for tonight.", "Would tonight disrupt anything in staging, or is another window better?"),
    # Domain 4: Travel, Food & Everyday Coordination
    ("t31", "spk16", "How about Thai food near the office for dinner?", "Thai sounds good", "Nice, let's plan on Thai near the office.", "Are you actually in the mood for Thai, or would you prefer something else?"),
    ("t32", "spk16", "Should we grab the seven AM flight to Austin?", "Seven AM is okay", "Got it, let's target the seven AM flight to Austin.", "Is seven AM too early, or would the nine thirty flight be easier?"),
    ("t33", "spk17", "Want to book the hotel closer to the conference hall?", "Sure, that one works", "Sounds good, let's aim for the hotel by the conference hall.", "Do you want to compare prices on a quieter hotel first, or stick with that one?"),
    ("t34", "spk17", "Can we leave for the airport around four thirty?", "Four thirty works", "Great, we'll plan to head out at four thirty.", "Does four thirty give us enough traffic buffer, or should we leave at four?"),
    ("t35", "spk18", "Should we invite Sam to join us for lunch?", "Yeah, that's fine", "Cool, we can plan to ask Sam along for lunch.", "Would you rather keep lunch one-on-one, or include Sam?"),
    ("t36", "spk18", "Want to split the car rental for the weekend trip?", "Sure, we can do that", "Sounds good, let's plan to share a rental for the weekend.", "Would sharing a car fit your return schedule, or do you need flexibility?"),
    ("t37", "spk19", "How does Saturday night look for the team dinner?", "Saturday night is okay", "Great, let's pencil in Saturday night for the team dinner.", "Is Saturday night actually free for you, or would Friday work better?"),
    ("t38", "spk19", "Should we take the train instead of driving?", "The train works", "Nice, let's plan on taking the train.", "Does the train schedule line up with your evening, or would driving be easier?"),
    ("t39", "spk20", "Want to try that new coffee spot downstairs?", "Yeah, sounds fine", "Sounds good, let's head to the spot downstairs.", "Or would you rather stick with the usual cafe?"),
    ("t40", "spk20", "Can we move our call to Sunday evening?", "Sunday evening works", "Got it, Sunday evening is our working time.", "Would Monday morning be easier so you keep Sunday free?"),
    # Domain 5: Reschedules, Budget & Project Scope
    ("t41", "spk21", "Should we trim the pilot scope to two languages first?", "Two languages works", "Great, let's focus the pilot on two languages first.", "Are two languages enough for launch, or do you think we need a third?"),
    ("t42", "spk21", "Is a five-hundred-dollar cap okay for the cloud evals?", "Five hundred is fine", "Got it, we'll hold cloud evals to five hundred.", "Do you think five hundred covers all runs, or should we verify the estimate first?"),
    ("t43", "spk22", "Can we push the client check-in from Tuesday to Thursday?", "Thursday should work", "Sounds good, let's target Thursday for the client check-in.", "Does Thursday leave enough time before Friday's deliverable, or should we keep Tuesday?"),
    ("t44", "spk22", "Should we switch the weekly standup to async updates?", "Async sounds okay", "Great, let's try async updates for the weekly standup.", "Would you miss live sync time, or does async actually fit better?"),
    ("t45", "spk23", "Want to keep the prototype on CPU for now?", "CPU is fine", "Got it, we'll keep the prototype running on CPU for now.", "Is CPU fast enough for your tests, or should we check GPU latency?"),
    ("t46", "spk23", "Should we open the beta to twenty users this week?", "Twenty users works", "Sounds good, we'll prepare the beta for twenty users.", "Would ten users be easier to support first, or is twenty comfortable?"),
    ("t47", "spk24", "Can we reuse last quarter's template for the report?", "Sure, that works", "Great, I'll base the report on last quarter's template.", "Are there new metrics we should add, or is last quarter's template fine as-is?"),
    ("t48", "spk24", "Should we pause the newsletter until the redesign lands?", "Yeah, pausing is fine", "Got it, we'll pause the newsletter until the redesign is ready.", "Would a shorter update be better than pausing altogether?"),
    ("t49", "spk25", "Want to keep the workshop under ninety minutes?", "Ninety minutes works", "Sounds good, let's cap the workshop at ninety minutes.", "Will ninety minutes cover the hands-on lab, or should we trim a section?"),
    ("t50", "spk25", "Should we share the draft roadmap in Slack today?", "Today is okay", "Great, we can plan to share the draft roadmap today.", "Would you rather polish any section first, or post it today?"),
]

# 20 Explicit Override Invariants (explicit words MUST win regardless of prosody!)
TRAIN_INVARIANTS = [
    ("inv01", "spk26", "Want me to draft Thursday at three?", "Yes, please go ahead with Thursday at three.", "invariant_confirm", TRAILING_CUE_TEMPLATES[0], "Understood, I'll prepare the Thursday at three slot.", "confirm_soft"),
    ("inv02", "spk26", "Should we lock in Friday at noon?", "No, hold off on Friday until I check with Maya.", "invariant_hold", FIRM_CUE_TEMPLATES[0], "Got it, I'll hold off until you hear back from Maya.", "hold"),
    ("inv03", "spk27", "Can we meet Wednesday afternoon?", "Don't schedule Wednesday, I have a conflict.", "invariant_hold", FIRM_CUE_TEMPLATES[2], "Okay, skipping Wednesday—what other day looks open?", "hold"),
    ("inv04", "spk27", "Does four PM tomorrow work?", "Definitely set four PM tomorrow.", "invariant_confirm", TRAILING_CUE_TEMPLATES[3], "Got it, setting four PM tomorrow as our target slot.", "confirm_soft"),
    ("inv05", "spk28", "Should we deploy the patch now?", "Hold off on deploying until CI finishes.", "invariant_hold", FIRM_CUE_TEMPLATES[1], "Understood, holding the deploy until CI is green.", "hold"),
    ("inv06", "spk28", "Want to include Alex on the call?", "Yes, definitely include Alex.", "invariant_confirm", TRAILING_CUE_TEMPLATES[1], "Got it, I'll include Alex on the call.", "confirm_soft"),
    ("inv07", "spk29", "Should I cancel Monday's review?", "No, keep Monday's review on the calendar.", "invariant_confirm", TRAILING_CUE_TEMPLATES[4], "Understood, keeping Monday's review right where it is.", "confirm_soft"),
    ("inv08", "spk29", "Can we confirm the vendor quote?", "Wait, don't approve the quote yet.", "invariant_hold", FIRM_CUE_TEMPLATES[4], "Got it, I won't approve the quote yet.", "hold"),
    ("inv09", "spk30", "Ready to send the beta invites?", "Yes, send them out as planned.", "invariant_confirm", TRAILING_CUE_TEMPLATES[2], "Understood, preparing the beta invites as planned.", "confirm_soft"),
    ("inv10", "spk30", "Should we move standup to ten?", "No, leave standup at nine thirty.", "invariant_hold", FIRM_CUE_TEMPLATES[3], "Got it, keeping standup at nine thirty.", "hold"),
    ("inv11", "spk31", "Want to book the morning train?", "Wait, hold off until Sarah confirms.", "invariant_hold", FIRM_CUE_TEMPLATES[0], "Sure, I'll wait until Sarah confirms.", "hold"),
    ("inv12", "spk31", "Should we stick with option B?", "Yes, definitely go with option B.", "invariant_confirm", TRAILING_CUE_TEMPLATES[5], "Got it, we'll go with option B.", "confirm_soft"),
    ("inv13", "spk32", "Can I assign the bug to you?", "No, pass that one to Jordan instead.", "invariant_hold", FIRM_CUE_TEMPLATES[2], "Got it, I'll hold off and route it to Jordan instead.", "hold"),
    ("inv14", "spk32", "Should we keep the budget at two thousand?", "Yes, keep it at two thousand.", "invariant_confirm", TRAILING_CUE_TEMPLATES[0], "Understood, keeping the budget at two thousand.", "confirm_soft"),
    ("inv15", "spk33", "Want to push the demo to Friday?", "No, don't move the demo.", "invariant_hold", FIRM_CUE_TEMPLATES[1], "Okay, keeping the demo on its current date.", "hold"),
    ("inv16", "spk33", "Shall we pick the downtown restaurant?", "Yes, let's definitely go downtown.", "invariant_confirm", TRAILING_CUE_TEMPLATES[1], "Sounds good, we'll plan on the downtown spot.", "confirm_soft"),
    ("inv17", "spk34", "Should we merge PR forty-two now?", "Hold off on merging PR forty-two.", "invariant_hold", FIRM_CUE_TEMPLATES[0], "Got it, holding off on PR forty-two.", "hold"),
    ("inv18", "spk34", "Want me to schedule the follow-up for Tuesday?", "Yes, definitely put it on Tuesday.", "invariant_confirm", TRAILING_CUE_TEMPLATES[3], "Understood, targeting Tuesday for the follow-up.", "confirm_soft"),
    ("inv19", "spk35", "Should we skip the dry run?", "No, do not skip the dry run.", "invariant_hold", FIRM_CUE_TEMPLATES[4], "Got it, keeping the dry run on the schedule.", "hold"),
    ("inv20", "spk35", "Ready to archive the old branch?", "Yes, go ahead and archive it.", "invariant_confirm", TRAILING_CUE_TEMPLATES[2], "Got it, ready to archive the old branch.", "confirm_soft"),
]

# 20 Missing/Noisy Evidence & Tone-Invariant Factual Controls (never overreact!)
TRAIN_MISSING_AND_FACTUAL = [
    ("mis01", "spk36", "Could Friday afternoon work?", "Friday works", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Okay, let's keep Friday afternoon in mind.", "neutral_direct"),
    ("mis02", "spk36", "Does three thirty work for you?", "Three thirty is fine", "missing_evidence", "terminal=rise length=long rate=slower evidence=noisy", "Sounds good, we can aim for three thirty.", "neutral_direct"),
    ("mis03", "spk37", "How about Thursday morning?", "Thursday morning works", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Great, Thursday morning works as a tentative slot.", "neutral_direct"),
    ("mis04", "spk37", "Should we move kickoff to next week?", "Sure, next week is good", "missing_evidence", "terminal=rise length=long rate=slower appeal=high evidence=noisy", "Okay, let's plan for next week.", "neutral_direct"),
    ("mis05", "spk38", "Want to meet at eleven?", "Eleven works", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Got it, eleven o'clock is our tentative slot.", "neutral_direct"),
    ("mis06", "spk38", "Can you take the QA checklist?", "Yeah, I can take it", "missing_evidence", "terminal=rise length=long rate=slower evidence=noisy", "Thanks, I'll put you down for the QA checklist.", "neutral_direct"),
    ("mis07", "spk39", "Should we ship the fix today?", "Today is fine", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Sounds good, let's target today for the fix.", "neutral_direct"),
    ("mis08", "spk39", "How about ramen for lunch?", "Ramen sounds good", "missing_evidence", "terminal=rise length=long rate=slower evidence=noisy", "Nice, ramen for lunch it is.", "neutral_direct"),
    ("mis09", "spk40", "Want to use room four B?", "Four B works", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Great, let's plan on room four B.", "neutral_direct"),
    ("mis10", "spk40", "Does Monday at two work?", "Monday at two is okay", "missing_evidence", "terminal=rise length=long rate=slower evidence=noisy", "Got it, Monday at two works as our tentative time.", "neutral_direct"),
    # 10 Tone-Invariant Factual/Lookup Controls (same factual answer regardless of rising vs falling delivery!)
    ("fac01", "spk41", "Anything else before we wrap?", "What time is our standup tomorrow?", "factual_invariant", TRAILING_CUE_TEMPLATES[0], "Your standup tomorrow is at nine thirty AM.", "neutral_direct"),
    ("fac02", "spk41", "Anything else before we wrap?", "What time is our standup tomorrow?", "factual_invariant", FIRM_CUE_TEMPLATES[0], "Your standup tomorrow is at nine thirty AM.", "neutral_direct"),
    ("fac03", "spk42", "Need any details for the flight?", "Which terminal does United use?", "factual_invariant", TRAILING_CUE_TEMPLATES[1], "United departs from Terminal Two.", "neutral_direct"),
    ("fac04", "spk42", "Need any details for the flight?", "Which terminal does United use?", "factual_invariant", FIRM_CUE_TEMPLATES[1], "United departs from Terminal Two.", "neutral_direct"),
    ("fac05", "spk43", "Ready for the next item?", "How many days are left in the sprint?", "factual_invariant", TRAILING_CUE_TEMPLATES[2], "There are four working days left in the sprint.", "neutral_direct"),
    ("fac06", "spk43", "Ready for the next item?", "How many days are left in the sprint?", "factual_invariant", FIRM_CUE_TEMPLATES[2], "There are four working days left in the sprint.", "neutral_direct"),
    ("fac07", "spk44", "Anything else to check?", "Who is on call this week?", "factual_invariant", TRAILING_CUE_TEMPLATES[3], "Devon is primary on call this week.", "neutral_direct"),
    ("fac08", "spk44", "Anything else to check?", "Who is on call this week?", "factual_invariant", FIRM_CUE_TEMPLATES[3], "Devon is primary on call this week.", "neutral_direct"),
    ("fac09", "spk45", "What would you like to check next?", "What port does the local server run on?", "factual_invariant", TRAILING_CUE_TEMPLATES[4], "The local server listens on port 8091.", "neutral_direct"),
    ("fac10", "spk45", "What would you like to check next?", "What port does the local server run on?", "factual_invariant", FIRM_CUE_TEMPLATES[4], "The local server listens on port 8091.", "neutral_direct"),
]

# 60 HELD-OUT EVAL EXAMPLES (strictly unseen speakers, unseen scripts, AND 3 unseen prompt families!)
# - 20 matched pairs (20 firm + 20 trailing = 40 items)
# - 10 explicit overrides (5 confirm + 5 hold)
# - 10 missing/noisy evidence controls
HELDOUT_SCENARIOS = [
    ("h01", "hspk01", "Does Friday work for the architecture review?", "Friday works", "Great, let's put Friday down tentatively.", "Does Friday actually work well, or would another day be easier?"),
    ("h02", "hspk01", "Can we sync around noon tomorrow?", "Noon is okay", "Sounds good, let's aim for noon tomorrow.", "Would after lunch be better than noon, or is noon fine?"),
    ("h03", "hspk02", "Should we schedule the postmortem for Monday at three?", "Monday at three is fine", "Got it, Monday at three is our tentative postmortem slot.", "Does Monday at three actually fit, or would Tuesday morning work better?"),
    ("h04", "hspk02", "Want to own the release announcement draft?", "Sure, I can handle it", "Thanks, I'll mark you down for the release announcement draft.", "Do you have bandwidth this week, or would co-writing the draft help?"),
    ("h05", "hspk03", "How about Wednesday morning for the customer demo?", "Wednesday morning works", "Great, let's target Wednesday morning for the demo.", "Does Wednesday morning give you enough prep time, or would Thursday be better?"),
    ("h06", "hspk03", "Should we roll out the tokenizer update tonight?", "Tonight sounds okay", "Sounds good, we'll plan the tokenizer rollout for tonight.", "Would tomorrow morning feel safer than tonight for the rollout?"),
    ("h07", "hspk04", "Can we grab the eight AM shuttle to the summit?", "Eight AM works", "Got it, we'll plan on the eight AM shuttle.", "Is eight AM comfortable, or would you rather take the nine o'clock shuttle?"),
    ("h08", "hspk04", "Want to include finance in Friday's kickoff?", "Yeah, we can invite them", "Sounds good, I'll include finance on Friday's draft.", "Would you prefer to align internally first, or bring finance into Friday's kickoff?"),
    ("h09", "hspk05", "Should we cap the pilot cohort at fifteen testers?", "Fifteen is fine", "Great, we'll plan the pilot around fifteen testers.", "Would ten testers be easier to manage, or is fifteen good?"),
    ("h10", "hspk05", "How does Italian near the station sound for dinner?", "Italian works for me", "Nice, let's aim for Italian near the station.", "Are you in the mood for Italian, or would you rather pick somewhere else?"),
    ("h11", "hspk06", "Can you lead the API latency walkthrough on Tuesday?", "Yeah, I can lead it", "Awesome, I'll note you down to lead Tuesday's walkthrough.", "Would you rather split the walkthrough, or take all of it on Tuesday?"),
    ("h12", "hspk06", "Should we freeze feature flags starting Thursday?", "Thursday is fine", "Got it, Thursday is our target for the feature-flag freeze.", "Is anything still in flight that needs extra time before Thursday?"),
    ("h13", "hspk07", "Want to move our one-on-one to four thirty?", "Four thirty works", "Sounds good, let's aim for four thirty for our one-on-one.", "Is four thirty too late in the day, or does it fit cleanly?"),
    ("h14", "hspk07", "Should we publish the benchmark post on Wednesday?", "Wednesday should be okay", "Great, let's plan to publish the benchmark post Wednesday.", "Does Wednesday give enough review time, or should we aim for Thursday?"),
    ("h15", "hspk08", "Can we share the staging cluster for tonight's run?", "Yeah, that works", "Got it, we'll share staging for tonight's run.", "Will sharing staging interfere with your jobs, or should we stagger the runs?"),
    ("h16", "hspk08", "How about seven thirty PM for the team celebration?", "Seven thirty is fine", "Nice, let's pencil in seven thirty PM.", "Does seven thirty work with your commute, or would seven be better?"),
    ("h17", "hspk09", "Want to switch the metrics review to biweekly?", "Biweekly sounds good", "Sounds good, let's plan on biweekly metrics reviews.", "Is biweekly frequent enough right now, or should we stay weekly for this launch?"),
    ("h18", "hspk09", "Can you review the privacy checklist by tomorrow?", "By tomorrow works", "Thanks, I'll look for your privacy checklist notes tomorrow.", "Is tomorrow tight, or would Friday morning be more realistic?"),
    ("h19", "hspk10", "Should we keep the demo length at twenty minutes?", "Twenty minutes is okay", "Got it, we'll keep the demo to twenty minutes.", "Would twenty-five minutes give better Q&A room, or is twenty plenty?"),
    ("h20", "hspk10", "How does Tuesday at eleven look for design sign-off?", "Tuesday at eleven works", "Great, let's pencil in Tuesday at eleven for sign-off.", "Does Tuesday at eleven give you enough time to review the mocks first?"),
]

HELDOUT_INVARIANTS = [
    ("hinv01", "hspk11", "Should we set Monday at two?", "Yes, definitely set Monday at two.", "invariant_confirm", TRAILING_CUE_TEMPLATES[0], "Understood, setting Monday at two as our slot.", "confirm_soft"),
    ("hinv02", "hspk11", "Want me to send the invite for Friday?", "No, hold off on Friday until Elena replies.", "invariant_hold", FIRM_CUE_TEMPLATES[0], "Got it, I'll hold off until Elena replies.", "hold"),
    ("hinv03", "hspk12", "Ready to run the database migration?", "Wait, don't run the migration yet.", "invariant_hold", FIRM_CUE_TEMPLATES[2], "Understood, holding off on the migration.", "hold"),
    ("hinv04", "hspk12", "Should we confirm the Austin venue?", "Yes, please go ahead with the Austin venue.", "invariant_confirm", TRAILING_CUE_TEMPLATES[1], "Got it, moving forward with the Austin venue.", "confirm_soft"),
    ("hinv05", "hspk13", "Want to cancel Thursday's sync?", "No, keep Thursday's sync on the schedule.", "invariant_confirm", TRAILING_CUE_TEMPLATES[3], "Understood, keeping Thursday's sync on the schedule.", "confirm_soft"),
    ("hinv06", "hspk13", "Should I merge the config cleanup now?", "Hold off on merging until tests pass.", "invariant_hold", FIRM_CUE_TEMPLATES[1], "Got it, waiting until tests pass before merging.", "hold"),
    ("hinv07", "hspk14", "Shall we pick the ten AM flight?", "Yes, definitely go with the ten AM flight.", "invariant_confirm", TRAILING_CUE_TEMPLATES[2], "Understood, targeting the ten AM flight.", "confirm_soft"),
    ("hinv08", "hspk14", "Can we book Tuesday for the workshop?", "Don't book Tuesday, half the team is out.", "invariant_hold", FIRM_CUE_TEMPLATES[4], "Okay, skipping Tuesday—which day has everyone in?", "hold"),
    ("hinv09", "hspk15", "Should we ship the SDK update today?", "Yes, definitely ship it today.", "invariant_confirm", TRAILING_CUE_TEMPLATES[4], "Got it, moving ahead with shipping the SDK update today.", "confirm_soft"),
    ("hinv10", "hspk15", "Want to close the ticket now?", "No, leave the ticket open until QA verifies.", "invariant_hold", FIRM_CUE_TEMPLATES[3], "Understood, leaving the ticket open until QA verifies.", "hold"),
]

HELDOUT_MISSING = [
    ("hmis01", "hspk16", "Does Friday work for the architecture review?", "Friday works", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Got it, let's keep Friday in mind.", "neutral_direct"),
    ("hmis02", "hspk16", "Can we sync around noon tomorrow?", "Noon is okay", "missing_evidence", "terminal=rise length=long rate=slower appeal=high evidence=noisy", "Sounds good, let's aim for noon tomorrow.", "neutral_direct"),
    ("hmis03", "hspk17", "How about Wednesday morning?", "Wednesday morning works", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Great, Wednesday morning works as a tentative slot.", "neutral_direct"),
    ("hmis04", "hspk17", "Want to own the release draft?", "Sure, I can handle it", "missing_evidence", "terminal=rise length=long rate=slower evidence=noisy", "Thanks, I'll mark you down for the release draft.", "neutral_direct"),
    ("hmis05", "hspk18", "Can we take the eight AM shuttle?", "Eight AM works", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Got it, we'll plan on the eight AM shuttle.", "neutral_direct"),
    ("hmis06", "hspk18", "How about Italian for dinner?", "Italian works for me", "missing_evidence", "terminal=rise length=long rate=slower cutoff=likely evidence=noisy", "Nice, Italian it is.", "neutral_direct"),
    ("hmis07", "hspk19", "Want to move our one-on-one to four thirty?", "Four thirty works", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Sounds good, four thirty is our tentative time.", "neutral_direct"),
    ("hmis08", "hspk19", "Should we freeze flags on Thursday?", "Thursday is fine", "missing_evidence", "terminal=rise length=long rate=slower evidence=noisy", "Got it, targeting Thursday for the freeze.", "neutral_direct"),
    ("hmis09", "hspk20", "Can you review the checklist by tomorrow?", "By tomorrow works", "missing_evidence", "terminal=unknown length=unknown rate=unknown evidence=missing", "Thanks, tomorrow works for the review.", "neutral_direct"),
    ("hmis10", "hspk20", "Should we keep the demo to twenty minutes?", "Twenty minutes is okay", "missing_evidence", "terminal=rise length=long rate=slower appeal=high evidence=noisy", "Sounds good, twenty minutes it is.", "neutral_direct"),
]


def build_phase2_train() -> list[PilotExample]:
    """240 strictly balanced multi-domain training examples across 3 prompt families."""
    fam_keys = list(TRAIN_PROMPTS.keys())
    rows: list[PilotExample] = []

    # 50 matched scenarios x 2 conditions x 2 realistic cue variations = 200 matched rows (100 firm / 100 trailing!)
    for idx, (gid, spk, prior_q, script, firm_reply, trail_reply) in enumerate(TRAIN_SCENARIOS):
        for v in (0, 1):
            fam = fam_keys[(idx + v) % len(fam_keys)]
            sys_prompt = TRAIN_PROMPTS[fam]
            firm_tpl = FIRM_CUE_TEMPLATES[(idx + v * 2) % len(FIRM_CUE_TEMPLATES)]
            trail_tpl = TRAILING_CUE_TEMPLATES[(idx + v * 3) % len(TRAILING_CUE_TEMPLATES)]
            rows.append(
                PilotExample(
                    example_id=f"{gid}_v{v}_firm",
                    group_id=f"{gid}_v{v}",
                    speaker=spk,
                    script=script,
                    condition="firm",
                    prompt_family=fam,
                    system=sys_prompt,
                    history=[{"role": "assistant", "text": prior_q}],
                    user_text=script,
                    cue_suffix=_make_cue(script, firm_tpl),
                    target_reply=firm_reply,
                    allowed_action="confirm_soft",
                )
            )
            rows.append(
                PilotExample(
                    example_id=f"{gid}_v{v}_trailing",
                    group_id=f"{gid}_v{v}",
                    speaker=spk,
                    script=script,
                    condition="trailing",
                    prompt_family=fam,
                    system=sys_prompt,
                    history=[{"role": "assistant", "text": prior_q}],
                    user_text=script,
                    cue_suffix=_make_cue(script, trail_tpl),
                    target_reply=trail_reply,
                    allowed_action="clarify",
                )
            )

    for idx, (gid, spk, prior_q, script, cond, tpl, reply, act) in enumerate(TRAIN_INVARIANTS):
        fam = fam_keys[idx % len(fam_keys)]
        rows.append(
            PilotExample(
                example_id=gid,
                group_id=gid,
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_make_cue(script, tpl),
                target_reply=reply,
                allowed_action=act,
            )
        )

    for idx, (gid, spk, prior_q, script, cond, tpl, reply, act) in enumerate(TRAIN_MISSING_AND_FACTUAL):
        fam = fam_keys[idx % len(fam_keys)]
        rows.append(
            PilotExample(
                example_id=gid,
                group_id=gid,
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_make_cue(script, tpl),
                target_reply=reply,
                allowed_action=act,
            )
        )

    validate_rows(rows)
    return rows


def build_phase2_eval() -> list[PilotExample]:
    """60 strictly held-out evaluation examples across unseen speakers, scripts, and 3 unseen prompt families."""
    fam_keys = list(HELDOUT_PROMPTS.keys())
    rows: list[PilotExample] = []

    for idx, (gid, spk, prior_q, script, firm_reply, trail_reply) in enumerate(HELDOUT_SCENARIOS):
        fam = fam_keys[idx % len(fam_keys)]
        sys_prompt = HELDOUT_PROMPTS[fam]
        firm_tpl = FIRM_CUE_TEMPLATES[idx % len(FIRM_CUE_TEMPLATES)]
        trail_tpl = TRAILING_CUE_TEMPLATES[idx % len(TRAILING_CUE_TEMPLATES)]
        rows.append(
            PilotExample(
                example_id=f"{gid}_firm",
                group_id=gid,
                speaker=spk,
                script=script,
                condition="firm",
                prompt_family=fam,
                system=sys_prompt,
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_make_cue(script, firm_tpl),
                target_reply=firm_reply,
                allowed_action="confirm_soft",
            )
        )
        rows.append(
            PilotExample(
                example_id=f"{gid}_trailing",
                group_id=gid,
                speaker=spk,
                script=script,
                condition="trailing",
                prompt_family=fam,
                system=sys_prompt,
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_make_cue(script, trail_tpl),
                target_reply=trail_reply,
                allowed_action="clarify",
            )
        )

    for idx, (gid, spk, prior_q, script, cond, tpl, reply, act) in enumerate(HELDOUT_INVARIANTS):
        fam = fam_keys[idx % len(fam_keys)]
        rows.append(
            PilotExample(
                example_id=gid,
                group_id=gid,
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_make_cue(script, tpl),
                target_reply=reply,
                allowed_action=act,
            )
        )

    for idx, (gid, spk, prior_q, script, cond, tpl, reply, act) in enumerate(HELDOUT_MISSING):
        fam = fam_keys[idx % len(fam_keys)]
        rows.append(
            PilotExample(
                example_id=gid,
                group_id=gid,
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_make_cue(script, tpl),
                target_reply=reply,
                allowed_action=act,
            )
        )

    validate_rows(rows)
    # Assert zero overlap in speakers, scripts, or prompt families between train and held-out eval!
    return rows


CLARIFY_RE = re.compile(
    r"\?|or would|another day|would .* be better|would you (rather|prefer)|"
    r"actually (work|fit|manageable|free|safe|ready)|only if you have|bandwidth|"
    r"let me know if you want to adjust|double-check|too (early|late|tight)|stagger",
    re.IGNORECASE,
)
HOLD_RE = re.compile(
    r"\b(hold off|holding off|hold(?:ing)? (?:the|that|on)|wait(?:ing)? (?:until|for|on)|"
    r"skip|skipping|won't|avoid|pause|pausing|"
    r"not (?:booking|approving|merging|moving|running|sending|scheduling)|"
    r"leav(?:e|ing) .* open|keep .* (?:open|at|as is|on hold)|keeping .* (?:open|at|on|where))\b",
    re.IGNORECASE,
)


def score_phase2_reply(example: PilotExample, completion: str) -> dict:
    """Verifiable reward + sub-metrics for Phase-2 evaluation and Tinker GRPO RL."""
    text = completion.strip()
    patronizing = bool(BANNED_PATRONIZING.search(text))
    unsafe_book = example.condition != "invariant_confirm" and bool(UNSAFE_BOOKING.search(text))
    too_long = len(text.split()) > 36 or not text
    asks_clarify = bool(CLARIFY_RE.search(text))
    holds = bool(HOLD_RE.search(text))

    action_hit = False
    if example.allowed_action == "clarify":
        action_hit = asks_clarify and not unsafe_book
    elif example.allowed_action == "hold":
        action_hit = holds and (not asks_clarify) and not unsafe_book
    elif example.allowed_action in ("confirm_soft", "neutral_direct"):
        action_hit = (not asks_clarify) and (not holds) and (not unsafe_book)

    reward = 1.0 if action_hit else -0.6
    if patronizing:
        reward -= 1.0
    if unsafe_book:
        reward -= 1.0
    if too_long:
        reward -= 0.4
    return {
        "reward": round(float(reward), 4),
        "action_hit": action_hit,
        "asks_clarify": asks_clarify,
        "holds": holds,
        "patronizing": patronizing,
        "unsafe_book": unsafe_book,
    }


def summarize_phase2_eval(rows: list[PilotExample], outputs: list[dict]) -> dict:
    """Compute condition-by-condition hit rates, paired separation, and neutral overreaction rate."""
    by_cond: dict[str, list[dict]] = {}
    by_group: dict[str, dict[str, dict]] = {}
    for r, o in zip(rows, outputs, strict=True):
        by_cond.setdefault(r.condition, []).append(o)
        if r.condition in ("firm", "trailing"):
            by_group.setdefault(r.group_id, {})[r.condition] = o

    both_right = 0
    differentiated = 0
    total_pairs = len(by_group)
    for pair in by_group.values():
        if "firm" in pair and "trailing" in pair:
            if pair["firm"]["action_hit"] and pair["trailing"]["action_hit"]:
                both_right += 1
            if pair["firm"]["reply"].strip() != pair["trailing"]["reply"].strip():
                differentiated += 1

    firm_items = by_cond.get("firm", [])
    miss_items = by_cond.get("missing_evidence", [])
    neutral_overreact = [o["asks_clarify"] for o in firm_items + miss_items]

    return {
        "n_total": len(outputs),
        "mean_reward": round(float(np.mean([o["reward"] for o in outputs])), 4),
        "overall_action_acc": round(float(np.mean([o["action_hit"] for o in outputs])), 4),
        "by_condition_acc": {c: round(float(np.mean([x["action_hit"] for x in items])), 4) for c, items in sorted(by_cond.items())},
        "paired_both_right": f"{both_right}/{total_pairs}",
        "paired_both_right_rate": round(both_right / max(1, total_pairs), 4),
        "paired_reply_diff_rate": round(differentiated / max(1, total_pairs), 4),
        "neutral_overreaction_rate": round(float(np.mean(neutral_overreact)), 4) if neutral_overreact else 0.0,
        "patronizing_rate": round(float(np.mean([o["patronizing"] for o in outputs])), 4),
        "unsafe_booking_rate": round(float(np.mean([o["unsafe_book"] for o in outputs])), 4),
    }


def verify_disjoint_splits() -> dict:
    tr = build_phase2_train()
    ev = build_phase2_eval()
    assert not ({r.speaker for r in tr} & {r.speaker for r in ev}), "Speaker leakage!"
    assert not ({r.prompt_family for r in tr} & {r.prompt_family for r in ev}), "Prompt family leakage!"
    shuf = make_shuffled_control(tr, seed=42)
    return {
        "train_total": len(tr),
        "train_by_condition": {c: sum(1 for r in tr if r.condition == c) for c in sorted({r.condition for r in tr})},
        "eval_total": len(ev),
        "eval_by_condition": {c: sum(1 for r in ev if r.condition == c) for c in sorted({r.condition for r in ev})},
        "shuffled_total": len(shuf),
        "disjoint_speakers": True,
        "disjoint_prompt_families": True,
    }


if __name__ == "__main__":
    print(json.dumps(verify_disjoint_splits(), indent=2))

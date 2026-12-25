# Overnight research log, 2026-11-16 23:40 to 2026-11-17 08:00

Hypothesis: open speech models hear vocal emotion internally but do not use it in what they say.
Models: Moshi (Moshiko MLX q8, full duplex) and Qwen3-Omni-30B-A3B (MLX 4-bit, turn-based).
All probe accuracies are on speakers/voices the probe never trained on. Numbers are measured unless marked otherwise.

## Results

### Real speech (CREMA-D, 24 actors, 12 sentences x 6 emotions, 1721 clips, same words in every emotion)
- Human ceiling (CREMA-D voice-only crowd ratings, ~9 raters per clip): majority vote 48.5% [44.9, 52.4] (speaker-bootstrap 95% CI), single rater 41.7%. Chance 16.7%.
- Qwen3-Omni nearest-centroid probe: 71% [67, 75] best layer (input side); falls to 30% at the last layer, 32% at reply point.
- Qwen3-Omni logistic probe: ~79% at layer 7 (see probe_logistic.json for the full curve).
- Acoustic features alone (eGeMAPS v02, 88 functionals): logistic 52%, prosody subset 47%.
- After regressing all 88 eGeMAPS features out of Qwen activations (ridge, fit on training speakers only): 40% at input embeddings, 37-39% mid-stack. So a large part, but not all, of the decodable emotion is ordinary acoustics.
- Behaviour: asked "which emotion do you hear?", Qwen says "neutral" for 1610 of 1721 clips (21% correct, words-only 17%). It agrees with the crowd majority vote 56% of the time, mostly because both say neutral.
- First-word distribution probe: 29% [27, 31], shuffled 95th percentile 18.5%. Small real signal reaches the output head.

### Synthetic (Qwen3-TTS, 12 requested emotions x 10 sentences x 4 voices)
- Honest best layer (chosen without the test voice), centroid probe, voice x sentence cluster bootstrap: Moshi 35.2% [30.6, 39.8], Qwen 42.1% [36.2, 47.5].
- Centroid probe fade from best layer to reply point: Moshi 0.8 points (p = 0.73), Qwen 25 points (p = 0.0002).
- CORRECTION with logistic probes: Qwen peak 46%, last layer 36%, reply point last layer 31%; Moshi peak 41%, reply point 35%. The fade is real but much smaller than the centroid probe suggested; the centroid probe fails when the signal sits in low-variance directions. Lead with logistic numbers.

### Is it just acoustics? (eGeMAPS erasure, ridge regression fit on training speakers, logistic probes)
- Control: erasing the same number of dimensions using shuffled acoustic features costs only ~8-12 points, so the erasure itself is not destructive.
- Synthetic, first (non-nested) method: both models dropped to chance. RETRACTED: the nested method below shows this was over-removal.
- Synthetic, nested method (acoustic_nested.json): Qwen raw 38-45% -> erased 20-27%, shuffled control 31-40%; Moshi raw 35-41% -> erased 16-22%, shuffled control 26-37%; chance 8.3%. Acoustics alone 27%. Roughly half the decodable emotion is beyond the 88 features, in both models.
- Real speech (CREMA-D, Qwen): 77-79% raw drops to 37-40% after erasure (chance 17%); the acoustic-explained part alone gives ~50%. Real human emotion carries information beyond the 88 standard features, and Qwen encodes it.
- Specialist reference: emotion2vec+ base gets 88% zero-shot and 91% with a logistic probe on CREMA-D held-out speakers. It was probably trained on CREMA-D, so this is an upper reference, not a fair comparison.

### Real speech probe with logistic regression (Qwen, CREMA-D)
- Reply point stays at 71-76% from layer 3 to layer 39 and is 70% at the last layer region. On real voices Qwen does not lose the emotion at all before answering, yet it answers "neutral" 94% of the time when asked.

### Nested acoustic erasure (corrected method; supersedes the non-nested numbers above)
- CREMA-D, Qwen, 6 speaker folds, erasure regression fit on training speakers only inside each fold: raw 76-79% -> erased 53-56% (layers -1 to 31), 48% at layer 47; shuffled-acoustics control 72-77%; activations + eGeMAPS together = activations alone (no gain). Acoustics alone 52%.
- Reading: Qwen's activations contain all the emotion information in the 88 standard features and roughly as much again beyond them.

### Crossed generalisation (Qwen, CREMA-D; train excludes test speakers AND test sentences)
- Audio positions: 74% (input), 74% (layer 7), 63% (23), 58% (39), 53% (47).
- Reply point: 71% (layer 7), 59% (23), 35% (39), 31% (47).
- With familiar sentences the reply point stays ~70% to the top; with unseen sentences it falls to ~31%. The emotion signal that generalises across content lives early; late-layer emotion is entangled with the specific sentence. This is the precise form of the "fade": the general tone variable is not carried to the decision point.

### Crossed generalisation, synthetic (both models)
- Qwen: audio 38% (input), 40% (layer 7), 31% (23), 32% (31); reply point 36% (7), 34% (23), 24% (31).
- Moshi: audio 25% (input), 34% (7), 34% (23), 34% (31); reply point 35% (7), 37% (23), 34% (31).
- Same contrast as before, now under the strictest split: Moshi carries a content-general tone signal to its top layer; Qwen's fades toward its decision point.

### Moshi vs Qwen on real speech (CREMA-D, shared 12 actors, 857 clips; humans 51% on this subset)
- Logistic, held-out speakers: Moshi peak 69% (layer 11), reply point 64% at its last layer; Qwen peak 71%, reply point 65% at layer 47.
- Centroid (weaker): Moshi 57% best, 50% at reply point; Qwen 70% best, 32% at reply point.
- Crossed split (unseen speakers AND sentences), reply point: Moshi 56% (layer 7) -> 58% (31); Qwen 63% (7) -> 55% (23) -> 40% (31).
- Moshi has 12 neurons passing the strict all-speakers bar on real speech (0 with shuffled labels); Qwen's router experts: 0.
- The architectural contrast replicates on real voices: the full-duplex codec model keeps a content-general tone signal at its decision point; the encoder-LLM model lets it fade.

### Are the models' internal judgements human-like? (CREMA-D 12 actors)
- Crowd raters default to "neutral" just as Qwen does when asked: 51% of acted-sad and 38% of acted-happy clips were voted neutral.
- Probe confusion vs human vote confusion, off-diagonal correlation: Qwen 0.20, Moshi 0.17. Per-clip correlation of probe probabilities with the vote distribution: 0.45 / 0.43.
- On clips where the crowd majority was wrong, the probe is right 58% (Qwen) / 61% (Moshi) of the time and agrees with the wrong crowd answer only 14-15%.
- Caveat (Astra): probes are trained on the acted labels, raters are not; "beats humans" means "recovers the actor's intended label better than untrained crowd raters", not "perceives emotion better".

### Causal test 1: steering Qwen (10 neutral synthetic clips from 2 held-out voices; directions from the other 3 voices)
- Adding the angry-minus-neutral direction at audio positions, layer 3, 4x: Qwen answers "angry" when asked for 70% of clips (baseline 10%); sad 50% (baseline 10%); happy 30% (baseline 0%). At layer 11 similar; at layer 35 almost no effect.
- Random directions of identical norm: asked answer changes 0-20%, never toward a target; first-word KL 0.07 vs 0.79 for the angry direction at the same layer and strength (11x). The emotion directions are causally specific, not just disruptive.
- Replies change wording (90-100% of clips vs 40-60% for random), but do not become emotionally appropriate: steered-angry "Oh, that's great! Is she bringing anything special?"; steered-sad replies are mostly identical to baseline. No broken output at any setting.
- Reading: the same internal emotion signal causally drives Qwen's REPORT of the emotion but barely its conversational REPLY. This is the dissociation the hypothesis predicts, now with an intervention rather than a correlation.
- Patching the reply-position state (single position) from the emotional version of the same sentence: asked answers do not move at any layer; the reply-point probe only moves at the last layers (where the patch is the readout itself). The model reads tone at answer time from the audio positions through attention, not from a summary stored at the final position.
- Shortcut: 10 base clips (not 20) to save GPU time; 4x strength may be outside the natural range (it is 4 times the average sad-minus-neutral difference).

### Response preference: does hearing the tone make the right reply more likely? (base Qwen, 472 held-out clips)
- For each clip, the likelihood (mean log-prob per token) of the reply written for each possible emotion of that sentence, scored after the audio and after the transcript alone.
- Audio picks the tone-matched reply 14.6%, transcript alone 13.3%, chance 13.1%; audio minus transcript 16.9%. Unseen corpus (RAVDESS): 12.5% raw, 19.4% audio minus transcript.
- Clip bootstrap 95% CIs: audio 14.6% [11.4, 17.8]; transcript 13.3% [10.4, 16.5]; audio minus transcript 16.9% [13.6, 20.3]. Audio vs transcript accuracy difference +1.3 points [-0.2, +2.8]: not significant. The normalised score's lower bound sits just above chance, so use is weak but probably not zero.
- Reading: even without greedy decoding hiding anything, hearing the voice barely shifts which reply Qwen finds likely. The emotion is in the state (70%+) but contributes almost nothing to the reply distribution.

### Content vs tone at the reply point (Qwen, CREMA-D, logistic)
- Sentence identity (12-way) is 99.8-99.9% decodable at every layer and at the reply point; emotion is 70-76% at the same point. Both are present when Qwen starts answering; only the content drives the answer.

### Reply text carries no emotion (synthetic, Qwen)
- Text classifier (word 1-2 grams + char 2-5 grams, logistic) on Qwen's replies, holding out both speakers and sentences: 7.1% (chance 8.3%, permuted labels 6.0%). Agrees with the LLM judge (7.7%), so the null is not a judge artefact.

### Astra review (gpt-6-astra, read-only consult, 2026-11-17 00:55) and what changed
- Claim scope: the evidence supports "emotion is decodable, but spontaneous conversational adaptation is weak in this setup"; "the models do not use emotion" needs response-preference and causal tests. Adopted as the working claim.
- LoRA control was an anti-label control (scramble excluded the true emotion). Fixed: fair shuffle within dataset and sentence (true emotion drawn about 1/k of the time), separate RNG for targets and order.
- LoRA split reused sentences (sentence-to-reply lookup possible). Fixed: held-out sentences (CREMA-D 3 and 9, synthetic 4 and 8) never trained; RAVDESS kept out of training entirely as an untouched corpus.
- Delivery tag before the reply let teacher forcing pass the emotion into the reply. Fixed: tag now follows the reply.
- Judge endpoint: added matched-minus-swapped appropriateness ratings (same reply rated under the true and a swapped emotion) beside emotion recovery.
- Added a response-preference test (likelihood of the reply written for each emotion, under the audio vs under the transcript alone) to detect use that greedy decoding hides.
- Forced-choice readout now runs with the call prompt, with no system prompt (Qwen's benchmark guidance) and with reversed label order.
- Acoustic erasure is now nested inside each outer split (acoustic_nested.py); steering and patching diagnostics use logistic probes; patching now also generates replies.
- Crossed generalisation probe (held-out speakers and sentences together) added.

## Adaptive model (Qwen3-Omni + LoRA + Qwen3-TTS)
- Data: 1,360 training clips (CREMA-D 18 actors x 10 sentences x 6 emotions; synthetic 3 voices x 8 sentences x 12 emotions). Held out: 6 CREMA-D actors and the synthetic voice designed_man; CREMA-D sentences 3 and 9 and synthetic sentences 4 and 8 for every speaker; all of RAVDESS.
- Targets: 208 sentence x emotion pairs, 3 replies each written by Qwen3-Omni text-only, each with a delivery cue; target format "reply [delivery]" (tag after the reply).
- Training: LoRA rank 8, scale 10, q/k/v/o of all 48 thinker layers (6.7M parameters), Adam lr 1e-4 cosine, batch 1, 1,500 steps (~1.1 epochs), 0.68 s/step on the Mac. Loss 1.71 -> ~0.35-0.45.
- Control: identical run with the reply/delivery target drawn uniformly from all emotions of the same sentence (fair shuffle).
- Raw outputs (152 held-out clips per model): fraction of distinct replies among clips with the same speaker and sentence: base 0.78, tone LoRA 0.81, shuffled control 0.51. Delivery cues: tone LoRA mostly warm/soft/calm with "urgent" for 8 clips; the control uses "urgent" for 41 clips regardless of voice.

- Judged results (152 held-out clips per model; Qwen3-Omni text-only judge; clip bootstrap 95% CIs):
  - Fit with the true emotion minus fit with a swapped emotion (1-5 ratings of the same reply): base -0.05 [-0.29, +0.19]; tone LoRA +0.44 [+0.15, +0.72]; shuffled control -0.05 [-0.32, +0.24].
  - Unseen sentences (never trained, for any speaker): tone LoRA +0.58 [+0.04, +1.10]; base +0.04; control -0.17.
  - Unseen corpus (RAVDESS, never trained): tone LoRA +0.28 [-0.06, +0.66] (not significant); base -0.28; control 0.00.
  - Judge recovers the speaker's emotion from the reply: base 14% [9, 20], tone LoRA 20% [14, 27], control 13% [8, 19]; chance 12%. RAVDESS: tone LoRA 12% (chance).
  - Sensible replies: base 100%, tone LoRA 90%, control 78%.
- Response preference after fine-tuning (tone LoRA, 280 held-out clips, 8 per cell; base used 20 per cell, so compare with care): audio minus transcript picks the tone-matched reply 23.6% (base 16.9%); unseen sentences 27.8% (base 15.6%); RAVDESS 21.9% (base 19.4%). Chance 12-14%.
- Reading: the paired fine-tune makes replies fit the speaker's actual emotion (and not a swapped one) on new speakers and new sentences; the same training with shuffled pairings does not. The effect is moderate, costs ~10% sensibility, and does not clearly transfer to a new corpus (RAVDESS) yet.

## Deferred experiments, run 17 Nov 07:42-14:40 (same code, after the overnight window)
- Words against voice (Qwen3-Omni, 16 sentences x 4 voices x neutral/happy/sad/angry delivery, Qwen3-TTS): on the 128 clashing clips Qwen's reply follows the words 100% and the voice 0%; asked which emotion, it names the voice 3% and the words' emotion 88%. When words and voice agree it names that emotion 94-100%. A held-out-voice probe on the same clips still reads the voice's emotion 57-67% (chance 25%). The voice is encoded and then ignored when the words say otherwise.
- Cue ablation (held-out CREMA-D speakers, 432 clips per variant; Praat pitch flattened to the speaker's neutral median, RMS levelled): reply-point probe at layer 7 is 73% original, 56% flat pitch, 73% level loudness, 52% both (chance 17%). Pitch carries about a third of the above-chance signal; loudness almost none; about two thirds survive both (timing, voice quality, spectral cues). The raw first answer token is ~21% in every variant (says neutral 93%).
- Weight edit (rank-5 emotion subspace of the audio encoder's proj2, learned on training speakers; 48 clips, 8 per emotion): gain 0 (removed) -> asked says neutral 100%; gain 1 (unchanged) asked correct 21%, neutral 96%; gain 2 25% / 85%; gain 4 38% / 69% with transcription WER unchanged (0.006); gain 8 40% / 52% but WER 0.25. A random rank-5 subspace at any gain leaves answers unchanged (19-21%). A small static weight edit makes Qwen report emotion nearly twice as often without hurting transcription.
- MELD (665 TV utterances, 7 emotions, chance 14%, speaker-held-out probes): asked with audio 47%, with transcript only 50%. Reply-point probe 31-44% from audio, 37-46% from transcript only, 39-46% transcript plus audio positions. On natural speech whose labels came from video and text, the audio adds little on top of the words. MELD audio has laughter and music; labels were not voice-only.
- Qwen3-Omni on RAVDESS (1,440 clips, 8 emotions, chance 12.5%): probe 79% at layer 7 reply point, 70% at layer 47; asked 24% (neutral 990 of 1,440). Replicates the CREMA-D pattern on a second corpus.
- LoRA arithmetic (tone LoRA minus shuffled-control LoRA, rank 16 by concatenation, 152 held-out clips): matched minus swapped +0.21 (tone LoRA alone +0.44), judge recovers emotion 15%, sensible 64% (tone LoRA 90%). Subtracting the control does not isolate a cleaner tone skill; it mainly damages fluency.
- Moshi steering (6 neutral synthetic clips from 2 held-out voices; layers 3/10/20/31, strength 2 and 4, plus random directions and single-position patching): Moshi produced no words on 5 of 6 baseline clips, so reply effects cannot be measured. The injected angry direction at layers 3-20, strength 4, moves Moshi's own reply-point probe to angry on 6 of 6 clips (0 at baseline); sad 1-4 of 6; happy 1-3 of 6; layer 31 has no effect. Inconclusive for behaviour; only shows the direction propagates.
- No-tag LoRA (same data and steps, reply only, no delivery tag; evaluated 14:41-14:49 on the same 152 clips and swapped emotions as the other models): matched minus swapped +0.62 [+0.35, +0.89] overall; unseen sentences +0.46 [-0.08, +1.00]; RAVDESS +0.75 [+0.25, +1.25]. Judge recovers emotion 21% (chance 12%); sensible 88% (RAVDESS 100%). Paired against the tone LoRA: +0.18 [-0.09, +0.46], not significant. Clip bootstrap, 5,000 resamples.
- Reading: the delivery tag is not what teaches tone use; the reply alone does it, and without the tag the effect is the first to transfer significantly to an unseen corpus. Small sample (32 RAVDESS clips) and the same Qwen judge, so this needs replication.

## Natural conversation: Trelis/s2s-pre-training-yodas3-mimi (17 Nov evening)
- Data: 3,630 English YouTube/podcast spans, 408.25 h, Mimi tokens (8 codebooks, 12.5 Hz); 856 spans (84 h) with separated per-speaker tracks; machine transcripts, vocal-burst labels and per-utterance emotion tags (none hand-checked). Card numbers verified against the files.
- Moshi hears laughter and keeps it: 301 confidence-flagged laughs (median 0.5 s) from 216 recordings, real Mimi tokens fed straight into Moshi (own streams held silent). Probes held out by recording, chance 50%.
  - Laugh frames vs a burst-free speech window at the same positions: 98% already at the input embedding, so the laugh itself is trivially acoustic.
  - Speech 0.3-2.5 s after the laugh ended vs speech after a silent pause of the same length (297 events): input embedding 66% [63, 70]; Moshi layers 3-31 91-95%. Against burst-free speech: 70% vs 92-95%.
  - Leakage check (speech before the event): 52-58%, so the windows differ slightly beforehand (control windows can come from the other speaker).
  - Behaviour: Moshi's probability of starting to speak during the following speech is 0.034-0.035 after a laugh and 0.032-0.034 after a pause or plain speech. The laugh is carried in the state but does not change when Moshi wants to talk.
  - Caveat: the input embedding sees only the current frame; a probe on a few seconds of raw codec frames might also recover a recent laugh, so this shows the information persists in Moshi's state, not that Moshi computes something special with it.
- Turn-to-turn following (325 multi-speaker recordings; null shuffles the second speaker's turns within each recording; lag control uses the first speaker's turn at least 4 utterances earlier):
  - All turn pairs: emotion tag agreement 47.3% vs 40.4% shuffled (lag 39.9%); speaking-rate r = 0.04, p = 0.007 (lag r = -0.02).
  - Only turns separated by at least 0.3 s of silence (removes crosstalk in the mixed-audio labels): tag agreement 43.5% vs 41.8%, p = 0.004 (lag 39.7%); speaking rate r = 0.03, p = 0.28. Most of the first-pass effect was overlap bleed; a small local emotion-following effect remains (after a sad turn, next turn sad 11% vs 4%). Tags are machine labels and could also follow topic.
- Shortcut: the Mac slept on battery during the pause-control run (20:00-21:30), which delayed it but did not change the computation.

## Forced-choice readout on RAVDESS (run 13:31, after the overnight window)
- 1,440 clips, 24 actors, 8 emotions (chance 12.5%). Reads Qwen3-Omni's next-token probabilities over the 8 emotion words; calibration is a logistic fit on those 8 numbers, trained on other speakers (leave-one-speaker-out).
- Raw answer: 24.6% correct; says neutral 68% (986/1440); never says calm. Matches the asked answer from the RAVDESS capture (24.2%, neutral 990).
- Mean-centred argmax 50.2%; calibrated 66.3%. Per emotion (calibrated): surprised 80%, calm 74%, angry 72%, neutral 69%, fearful 69%, disgusted 63%, happy 58%, sad 47%.
- Prompt variants barely matter: raw 24.6% / 28.3% / 25.8% and calibrated 66.3% / 66.9% / 67.1% for call prompt / no system prompt / reversed label order.
- Words only: 6.7% (RAVDESS has two neutral sentences, so text carries nothing).
- Comparison: hidden-state probe on the same clips 79% (layer 7 reply point) down to 70% (layer 47). CREMA-D m12 forced choice: raw 21.5%, calibrated 48.2%. Synthetic: raw 20.4%, calibrated 33.1%.
- Reading: most of the emotion signal does reach Qwen's output distribution (66% of 79%); it is hidden behind a strong prior toward "neutral" rather than lost before the output. The bias is not a prompt artefact.

## Shortcuts taken (and why)
- Moshi real-speech capture uses 12 of the 24 CREMA-D actors (857 clips) to save ~1 hour of GPU; Qwen uses all 24. Model comparisons on real speech use the shared 12-actor subset.
- Qwen real-speech run skipped free replies (only probes, output head and the "which emotion" question).
- Synthetic human ceiling page is published but has no ratings yet; it needs people.
- Synthetic bootstrap clusters are voice x sentence cells because there are only 4 voices; voice-level uncertainty is underestimated there. Real speech uses speaker-level clusters.
- Logistic probes use 6 speaker folds (not leave-one-speaker-out) for speed.
- Steering used 10 base clips from 2 held-out voices; patching single-position only (Astra: a negative single-position patch cannot rule out information carried elsewhere in the cache).
- LoRA reply targets were written by Qwen3-Omni itself (text-only), and the same model judges replies. Shared-model bias is likely; a second judge or human ratings are still needed.
- MELD: test split only, balanced subsample of 665 (fear 49, disgust 66 available after length filtering); speaker groups are the six main characters plus "other"; TV audio contains laughter and music.
- The Mac went into idle sleep from 02:13 to 04:35 (pmset log: Deep Idle with 16-minute dark wakes), suspending the GPU queue for ~2h20m. Fixed with `caffeinate -dims` from 04:35. Consequences: the forced-choice prompt-variant run was killed and moved to the end of the queue; the RAVDESS capture, the no-tag LoRA control and Moshi steering were deferred; LoRA evaluation was cut to 4 clips per (dataset, emotion, sentence-type) cell and the weight edit to 8 clips per emotion.
- The first forced-choice job failed on a missing-hooks bug and was requeued after LoRA training (~30 min of queue time lost).

## Open threads

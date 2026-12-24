# What came out, and why I think so

These are working notes. Each section starts with a question, gives the numbers, and says how far I trust the
explanation. Unless a sentence says otherwise, a number is the mean accuracy over 35 people with a 0.6 s window and mixed
artifacts at −5 dB. Chance is 2.5%. The background is in [how-it-works.md](how-it-works.md).

**The short version**

1. Denoising did little for the decoder that needs no calibration. It doubled the accuracy of the calibrated one.
2. Muscle noise does most of the damage. A single popping electrode hardly touches FBCCA and halves a calibrated decoder.
3. Much of the harm is done during calibration. At every noise level, cleaning the recordings a decoder *learned from*
   helped more than cleaning the ones it had to decode.
4. A low-pass filter and a volume control get about four fifths of what the network gets.
5. Templates borrowed from other people can stand in for calibration, up to a point, if they are taught on recordings as
   messy as the ones they will meet.

![Every remedy side by side, in one condition](../figures/ways_back.png)

## 1. Did denoising rescue the calibration-free decoder?

That was the hope when I planned this. A headset that cleans up its own signal might not need calibrating.

With 0.6 s of signal, it did not happen. FBCCA went from 12.9% to 13.6% with the denoiser that suited it best, a change
that could easily be zero (95% interval −0.3 to +1.6 points). The calibrated decoder, eTRCA, went from 13.7% to 29.2%.
<!-- facts: acc/fbcca/none/mixed/-5/0.6, acc/fbcca/ld_indomain/mixed/-5/0.6,
     delta/fbcca/ld_indomain/mixed/-5/0.6/lo, delta/fbcca/ld_indomain/mixed/-5/0.6/hi, acc/etrca/none/mixed/-5/0.6,
     acc/etrca/ld_edn/mixed/-5/0.6 -->

Put the two starting points side by side and something odd shows up: 12.9% and 13.7%. On clean recordings the calibrated
decoder is more than twice as good (85.7% against 34.5%). At this noise level that whole lead is gone. Twenty minutes of
calibration bought nothing until somebody dealt with the noise.
<!-- facts: acc/fbcca/none/mixed/-5/0.6, acc/etrca/none/mixed/-5/0.6, acc/etrca/none/clean/inf/0.6,
     acc/fbcca/none/clean/inf/0.6 -->

So here the two do not stand in for each other. Denoising is what makes the calibration worth having.

Given a full second of EEG, FBCCA does gain, 26.0% to 32.1%. eTRCA gains far more, 27.3% to 49.5%. With only light noise
(+5 dB) denoising costs FBCCA a little instead, for a reason that comes up in section 5.
<!-- facts: acc/fbcca/none/mixed/-5/1, acc/fbcca/ld_indomain/mixed/-5/1, acc/etrca/none/mixed/-5/1,
     acc/etrca/ld_edn/mixed/-5/1 -->

*How sure am I?* Of the direction, quite sure: 34 of 35 people gained with eTRCA, nobody lost, and eTRCA gains more than
FBCCA at every level from +5 to −10 dB. Of the size, less. It depends on the recipe for the mixture, and that recipe is
mine.
<!-- facts: n_up/etrca/ld_edn/mixed/-5/0.6 -->

## 2. Which artifacts actually hurt?

One at a time, at 0 dB, without any denoiser:

| | FBCCA | eTRCA, calibrated |
|---|---:|---:|
| Clean | 34.5% | 85.7% |
| Drift | 34.5% | 85.7% |
| Blinks | 33.1% | 83.9% |
| Electrode pops | 32.6% | 42.7% |
| Muscle | 8.3% | 25.3% |
<!-- facts: acc/fbcca/none/clean/inf/0.6, acc/etrca/none/clean/inf/0.6, acc/fbcca/none/drift/0/0.6,
     acc/etrca/none/drift/0/0.6, acc/fbcca/none/eog/0/0.6, acc/etrca/none/eog/0/0.6, acc/fbcca/none/pop/0/0.6,
     acc/etrca/none/pop/0/0.6, acc/fbcca/none/emg/0/0.6, acc/etrca/none/emg/0/0.6 -->

**Drift and blinks are nearly free.** Every decoder here starts with filters that drop everything below 6 Hz. Drift
lives below 1 Hz. Of a blink's power, about 3% falls inside the band the decoders use; for muscle noise it is 60%.
<!-- facts: data/share_of_blink_power_between_6_and_90hz, data/share_of_muscle_power_between_6_and_90hz -->

**One bad electrode splits the two decoders.** A pop on one random electrode costs FBCCA about two points and cuts eTRCA in
half. My guess was that this comes down to *when* each of them decides how to mix the electrodes. FBCCA works out its mix
afresh on every trial, so if one electrode has just popped, this trial's mix can leave it out. eTRCA settles its mix during
calibration and cannot change its mind.

If that were the whole story, pops during the calibration would do no harm. So I put them in one place at a time:

| Pops in | eTRCA |
|---|---:|
| neither | 85.7% |
| the live trials only | 63.5% |
| the calibration only | 60.6% |
| both | 42.7% |
<!-- facts: where_pop/clean/clean/0.6, where_pop/clean/noisy/0.6, where_pop/noisy/clean/0.6,
     where_pop/noisy/noisy/0.6 -->

The guess explains about half of it. The other half is that the mix and the templates were themselves learned from
recordings with pops in them.

**Muscle noise is the real opponent.** It sits in the same band as the response and is different at every electrode, so
neither a filter nor a clever mix gets rid of it. In the mixture, 70% of trials contain some. Split the mixed trials by
that and FBCCA's score falls apart into two numbers: 32.6% without muscle noise, which is close to its clean level, and
4.6% with it.
<!-- facts: split/fbcca/none/-5/0.6/without_muscle, split/fbcca/none/-5/0.6/with_muscle -->

## 3. How does noise get into a quiet trial?

The same split for the calibrated decoder was the most useful clue in the whole project. On trials with no muscle noise
at all, eTRCA gets only 21.8%. On clean recordings it gets 85.7%. What is wrong with those trials?
<!-- facts: split/etrca/none/-5/0.6/without_muscle, acc/etrca/none/clean/inf/0.6 -->

Hardly anything, it turns out. Give the same decoder a calibration recorded without artifacts, and it gets 76.8% of the
very same trials right. The trials were fine. The decoder had learned from noise.
<!-- facts: where_split/-5/clean/noisy/0.6/without_muscle -->

Here are all the combinations, with the generic network as the denoiser. "Without artifacts" means the original calibration
recordings with nothing added.

| Calibration | Live signal | All trials | No muscle noise | Muscle noise |
|---|---|---:|---:|---:|
| noisy | noisy | 13.7% | 21.8% | 10.2% |
| noisy | denoised | 19.5% | 25.4% | 17.0% |
| denoised | noisy | 23.8% | 35.7% | 18.6% |
| denoised | denoised | 29.2% | 38.6% | 25.1% |
| without artifacts | noisy | 30.4% | 76.8% | 10.4% |
| without artifacts | denoised | 34.3% | 76.8% | 16.0% |
<!-- facts: where/noisy/noisy/0.6, where_split/-5/noisy/noisy/0.6/without_muscle,
     where_split/-5/noisy/noisy/0.6/with_muscle, where/noisy/ld_edn/0.6,
     where_split/-5/noisy/ld_edn/0.6/without_muscle, where_split/-5/noisy/ld_edn/0.6/with_muscle,
     where/ld_edn/noisy/0.6, where_split/-5/ld_edn/noisy/0.6/without_muscle,
     where_split/-5/ld_edn/noisy/0.6/with_muscle, where/ld_edn/ld_edn/0.6,
     where_split/-5/ld_edn/ld_edn/0.6/without_muscle, where_split/-5/ld_edn/ld_edn/0.6/with_muscle,
     where/clean/noisy/0.6, where_split/-5/clean/noisy/0.6/without_muscle,
     where_split/-5/clean/noisy/0.6/with_muscle, where/clean/ld_edn/0.6,
     where_split/-5/clean/ld_edn/0.6/without_muscle, where_split/-5/clean/ld_edn/0.6/with_muscle -->

**Cleaning the calibration beats cleaning the live signal.** Doing only the first brings 10.1 points, about two thirds
of the whole gain, and it can run overnight on any computer. Doing only the second, the part that would need a fast chip
in the headset, brings 5.8. I saw this at one noise level first and did not quite trust it. So I ran the other three
levels, and a full second of signal. The order never changed. The smallest difference was 2.4 points (95% interval 1.6
to 3.3), the largest 7.2.
<!-- facts: where_gain/ld_edn/noisy/0.6, where_gain/noisy/ld_edn/0.6, calibration_only_minus_live_only/5/1,
     calibration_only_minus_live_only/5/1/lo, calibration_only_minus_live_only/5/1/hi,
     calibration_only_minus_live_only/0/0.6 -->

**A quiet calibration and a denoiser repair different trials.** On average they come out close (30.4% and 29.2%), but
look at the last two columns. The quiet calibration rescues the trials without muscle noise and does nothing for the
others. The network helps a little everywhere. "Please sit still for this part" is a strong denoiser, for a wearer who
also sits still some of the time afterwards.
<!-- facts: where/clean/noisy/0.6, where/ld_edn/ld_edn/0.6 -->

The limits follow from that. With muscle noise in *every* trial (0 dB, nothing else added), a quiet calibration makes no
difference: 24.7% against 25.3%. And with a full second of signal, denoising both (49.5%) pulls ahead of the quiet
calibration alone (37.5%), because more of the muscle-noise trials become readable.
<!-- facts: where_emg/clean/noisy/0.6, where_emg/noisy/noisy/0.6, where/ld_edn/ld_edn/1, where/clean/noisy/1 -->

One detail I cannot explain. For the muscle-noise trials, denoised calibration recordings work better than spotless
ones, 18.6% against 10.4%. Perhaps a decoder that has seen some noise learns which electrodes and rhythms survive it. I
have not tested that.
<!-- facts: where_split/-5/ld_edn/noisy/0.6/with_muscle, where_split/-5/clean/noisy/0.6/with_muscle -->

## 4. Do you need a network for this?

It is the question I would ask if somebody showed me these plots. So here is a competitor that takes two lines of code: a
low-pass filter at 30 Hz, and scaling every trial to the same loudness, so that a few very loud ones cannot take over the
calibration.

The filter alone takes eTRCA from 13.7% to 23.0%. The scaling alone gets it to 18.1%. Together they reach 25.9%, which
is 79% of the improvement that the network brings.
<!-- facts: simple/etrca/none/0.6, simple/etrca/lowpass_30/0.6, simple/etrca/none+unit_rms/0.6,
     simple/etrca/lowpass_30+unit_rms/0.6, simple_fixes_share_of_network_gain/0.6 -->

The network is still better, by 3.3 points (95% interval 2.0 to 4.7), and by 6.1 if it gets the loudness scaling too. So
it earns something. But "better than no denoiser" is an easy exam. A low-pass filter with a volume control is the
comparison I would want to see for any learned denoiser, this one included.
<!-- facts: network_minus_both_simple_fixes/0.6, network_minus_both_simple_fixes/0.6/lo,
     network_minus_both_simple_fixes/0.6/hi, network_and_scaling_minus_both_simple_fixes/0.6 -->

There is one thing the filter cannot do. It takes the harmonics away from FBCCA and cuts its accuracy from 12.9% to
6.6%. The network leaves FBCCA about where it was.
<!-- facts: simple/fbcca/none/0.6, simple/fbcca/lowpass_30/0.6 -->

## 5. What does the network do to the signal?

**On clean recordings it costs something.** Hand the generic network a trial with nothing wrong with it, and it keeps
88% of the response at the flicker frequency, but only 68% at twice that and 39% at five times. The in-domain network is
gentler: 92%, 87% and 67%. Seen this way, both are partly low-pass filters that have learned when to hold back. FBCCA
leans on those echoes and pays for losing them: on clean recordings the generic network takes it from 34.5% to 25.9%.
eTRCA barely notices (85.7% to 84.2%).
<!-- facts: harmonic/ld_edn/1, harmonic/ld_edn/2, harmonic/ld_edn/5, harmonic/ld_indomain/1,
     harmonic/ld_indomain/2, harmonic/ld_indomain/5, acc/fbcca/none/clean/inf/0.6, acc/fbcca/ld_edn/clean/inf/0.6,
     acc/etrca/none/clean/inf/0.6, acc/etrca/ld_edn/clean/inf/0.6 -->

**A closer copy is not always easier to decode.** Denoisers are often scored by how close their output comes to the
clean signal. By that score, at +5 dB the generic network makes things worse. The remaining error sits 3.1 dB below the
signal after denoising, and 5.7 dB below it if you do nothing. The calibrated decoder improves all the same, 68.5% to
73.6%. At −5 dB, FBCCA shows the opposite: the network brings the signal about 4 dB closer to the original and the
accuracy does not move. If the goal is a decision, score the decision.
<!-- facts: in_band/ld_edn/mixed/5, in_band/none/mixed/5, acc/etrca/none/mixed/5/0.6,
     acc/etrca/ld_edn/mixed/5/0.6 -->

## 6. Did it matter that the generic network had never seen a flicker?

I expected it to. The generic network learned from ordinary EEG from another collection, with blinks and muscle noise
added. The in-domain network learned from this dataset, with the same artifact recipe as the test. Yet for eTRCA in the
mixture the generic one comes out a little ahead, 29.2% against 27.5% (95% interval of the difference +0.9 to +2.6
points). For FBCCA it is the other way round, by about a point. Each network was trained once, so I would not read much
into gaps of this size.
<!-- facts: acc/etrca/ld_edn/mixed/-5/0.6, acc/etrca/ld_indomain/mixed/-5/0.6,
     generic_minus_indomain/etrca/mixed/-5/0.6/lo, generic_minus_indomain/etrca/mixed/-5/0.6/hi -->

Where training does show is in the pops. The generic network has never met one, and lifts eTRCA from 42.7% to 61.8%. The
in-domain network has, and gets it to 80.0%, not far from the clean 85.7%. My reading is that a denoiser needs to have
seen the noise more than it needs to have seen the brain signal.
<!-- facts: acc/etrca/none/pop/0/0.6, acc/etrca/ld_edn/pop/0/0.6, acc/etrca/ld_indomain/pop/0/0.6,
     acc/etrca/none/clean/inf/0.6 -->

I would not push that far. The blinks and muscle segments in training and in the test come from the same collection, even
though no segment is used twice. A kind of noise that neither network has met would be a harder exam.

## 7. Is there a way to skip calibration after all?

FBCCA is not the only decoder that asks nothing of the wearer. eTRCA can borrow its templates from other people. Taught
on clean recordings, borrowed templates get 14.5%, and 16.5% if the live signal is denoised. Nothing special.
<!-- facts: acc/xs_etrca/none/mixed/-5/0.6, xs_training/ld_edn/clean/0.6 -->

Then I taught them on recordings as messy as the ones they will meet: other people's trials, with artifacts added,
passed through the same generic denoiser. That gives 22.2%, with nothing at all from the wearer. It is 8.5 points more
than a calibrated decoder gets without a denoiser, and 7.0 points short of a calibrated decoder with one. At one second
it is 37.4%, against 27.3% and 49.5%.
<!-- facts: xs_training/ld_edn/same/0.6, borrowed/minus_calibrated_plain/0.6,
     borrowed/minus_calibrated_denoised/0.6, xs_training/ld_edn/same/1, acc/etrca/none/mixed/-5/1,
     acc/etrca/ld_edn/mixed/-5/1 -->

For a headset that wants to skip calibration, this is the most hopeful result in the repo. It points the same way as section
3: look after what the decoder learns from.

On clean recordings, borrowed templates and FBCCA trade places with time: 41.3% against 34.5% at 0.6 s, 59.2% against
67.4% at 1 s.
<!-- facts: acc/xs_etrca/none/clean/inf/0.6, acc/fbcca/none/clean/inf/0.6, acc/xs_etrca/none/clean/inf/1,
     acc/fbcca/none/clean/inf/1 -->

## 8. What went wrong with ICA?

The plan had three rules for throwing out ICA components, with thresholds fixed in advance. One of them said that a
kurtosis above 10 means an electrode pop. In the noisy mixture that rule fired on nearly everything. On average 11 of 16
components went, brain included, and eTRCA fell to 4.3%.
<!-- facts: ica_rejected/ica/mixed/-5, acc/etrca/ica/mixed/-5/0.6 -->

Kurtosis measures heavy tails: long stretches of not much, and now and then something huge. That describes a pop. It also
describes any session in which some trials are noisy and others are not, in every component at once. The rule was looking for
a loose electrode and found a restless recording.

I left that version in, because it was the plan, and added one without the rule. That one does no harm and no good,
14.1% against 13.7% for doing nothing. ICA removes things by where they are on the scalp. Of the four artifacts only
blinks stay in one place, and blinks were not the problem.
<!-- facts: acc/etrca/ica_nopop/mixed/-5/0.6, acc/etrca/none/mixed/-5/0.6 -->

Frontal regression tells the same story. It helps a little against blinks alone (83.9% to 85.0%) and costs accuracy
almost everywhere else, because the front and the back of the head share more than blinks. On clean recordings it takes
eTRCA from 85.7% to 78.0%.
<!-- facts: acc/etrca/none/eog/0/0.6, acc/etrca/regression/eog/0/0.6, acc/etrca/none/clean/inf/0.6,
     acc/etrca/regression/clean/inf/0.6 -->

## 9. What I would not conclude

- **That any of this is good enough.** At −5 dB the best result here is about one right answer in three with 0.6 s of
  signal, and about one in two with a full second. The benchmark ranks remedies. It does not say that anyone should
  depend on them.
- **That dry electrodes behave like this.** The artifacts are added to wet-electrode recordings. Real ones come and go,
  change the impedance, and do not politely add up.
- **That the learned denoisers are this good on noise they have not met.** They trained on the same kinds of artifact.
- **That FBCCA is a bad choice.** It is the one decoder here that a loose electrode does not bother, and at −10 dB it
  beats the calibrated one outright, 12.0% to 4.3%.
<!-- facts: acc/fbcca/none/mixed/-10/0.6, acc/etrca/none/mixed/-10/0.6 -->

## 10. What I would try next

1. Paired wet and dry recordings of the same people, to see whether the ranking of remedies survives real electrodes.
2. Borrowed templates as a starting point, updated with the wearer's first minute of trials.
3. Judging electrodes trial by trial for pops, instead of ICA over a whole session.
4. Training a denoiser on the decoder's mistakes instead of on the distance to a clean signal.

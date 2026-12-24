# From a flickering square to an answer

This is the background reading for the benchmark: what the signal is, how three kinds of decoder read it, how it gets
broken here, and what each repair believes about noise. No EEG experience needed. If you already know what CCA does to
an SSVEP, skip to [Four ways to break a recording](#four-ways-to-break-a-recording).

What happened when all of this was run is in [findings.md](findings.md).

## The signal

Look at a square that flickers ten times a second. Within about a seventh of a second, a patch of cortex at the back of
your head starts following along at 10 Hz, with smaller echoes at 20 and 30. You don't have to try, and nobody has to
teach you. This is a steady-state visual evoked potential, or SSVEP.

Now put 40 squares on a screen and give each its own rhythm, from 8.0 to 15.8 Hz in steps of 0.2. Whichever one you
look at writes its frequency into your EEG. Read the frequency and you have read a choice, one out of 40, without a
muscle being asked for anything except keeping the eyes on a square.

Two things make this harder than it sounds.

**The echo is faint.** At the electrode where it is strongest (Oz, just above the bump at the back of your skull), one
second of recording holds the response at a median of −10.7 dB against everything else that electrode picks up. That is
about a twelfth of the power.

**The rhythms are close together.** In one second, a 10.0 Hz wave and a 10.2 Hz wave drift apart by a fifth of a cycle.
In 0.2 seconds, hardly at all.

You can always wait longer and get a clearer answer, but five seconds is a long time if you are trying to steer
something. So every result here comes with a *decision window*, from 0.2 to 1.0 seconds. The usual way to fold speed and accuracy
into one number is the information transfer rate, in bits per minute. It charges you for the window and also for the
half second it takes to move your eyes to the next square, which is why very short windows look less impressive than
one might hope.

## Three kinds of decoder

### Knowing nothing about the person: CCA and FBCCA

For each candidate frequency, write down what a perfect response could look like: a sine and a cosine at that
frequency, and at its first few multiples. Then ask: is there *any* way to mix the nine electrodes, and *any* way to mix
those waves, that makes the two look alike? Canonical correlation analysis finds the best pair of mixes and tells you
how well they match. Do that for all 40 candidates and pick the winner.

```math
\rho_k = \max_{w_x,\,w_y} \mathrm{corr}\left(w_x^\top X,\; w_y^\top Y_k\right)
```

FBCCA runs the same idea in five overlapping frequency bands and adds up the scores, so the fainter echoes at two and
three times the base frequency get a vote.

What I like about this method is how little it assumes. It re-solves its electrode mix from scratch on every single
trial. If one electrode is garbage today, today's mix can simply ignore it. Keep that in mind; it matters later.

It has a blind spot that is fun to check on paper. Someone looking at 12 Hz also produces 24 Hz. But 24 is three times
8, so the 8 Hz candidate can explain that part of the signal perfectly well. Without noise the two would tie.
([There is a test for it.](../tests/test_cca.py))

### Knowing this person: TRCA and eTRCA

If you can record someone looking at each square a few times, you don't need to guess what their response looks like.
You can average the trials into a template. Task-related component analysis adds one good question: which mix of
electrodes *repeats best* from trial to trial? Brain responses repeat. Noise doesn't.

```math
w_k = \arg\max_w \frac{w^\top S_k\, w}{w^\top Q_k\, w}
```

Here $S_k$ is how much different trials of target $k$ agree with each other, and $Q_k$ is how much signal there is in
total. The ensemble version, eTRCA, uses the filters of all 40 targets at once.

The price is the calibration. Five rounds of 40 squares at six seconds each is 20 minutes of staring at flicker before
the first useful output, and the headset has to sit the same way afterwards.

### Knowing other people: borrowed templates and a small network

The tempting middle road: let other people do the staring. Build the eTRCA filters and templates from everybody except
the wearer, or train a compact convolutional network (EEGNet style) on them. The wearer calibrates nothing. The catch is
that people's responses differ in timing and in where on the scalp they show up, so borrowed templates fit worse.

## Four ways to break a recording

The recordings are from a lab, with wet electrodes and people who were asked not to blink. To see what a rougher
headset would do, artifacts are added on purpose, at a known level.

| Artifact | In life | Here | Where it shows up |
|---|---|---|---|
| **Drift** | Sweat, an electrode slowly settling | Three very slow waves and a slope | Everywhere, with a different strength per electrode |
| **Blinks** | The eyeball is a small battery that turns | Real recorded eye movements | Strongest at the forehead, fading towards the back |
| **Pops** | A dry electrode loses contact for a moment | A jump that decays within 50 to 300 ms | One random electrode |
| **Muscle** | Jaw, neck, forehead | Real recorded muscle activity | Every electrode, each with its own noise |

![One trial with each artifact, before and after the filter every decoder uses](../figures/artifact_gallery.png)

The headline condition mixes them. Drift is always there. A blink joins in half the trials, muscle noise in 70%, a pop
in 20%.

**A trap in the units.** The level is given as a signal-to-noise ratio in dB, following EEGdenoiseNet, and that paper
takes the ratio of *amplitudes* where most people take the ratio of *powers*. So −5 dB here means the artifact is 3.2
times as large as the EEG. In the usual convention the same recording would be called −10 dB. Compare with other papers
carefully.

## What each repair believes about noise

A denoiser is a belief about what noise is. It works when the belief fits the artifact, so it is worth saying the
beliefs out loud.

**Frontal regression** believes that noise is *whatever the forehead also sees*. Take five electrodes above the eyes,
work out how much of the back of the head can be predicted from them, and subtract that. This suits blinks. It is
helpless against anything local, and it also throws away brain activity that the front and the back happen to share.

**ICA** believes that noise is *a source with a fixed place and a strange shape*. Unmix 16 channels into 16 components,
drop those that look like eyes, muscles or pops, and mix the rest back. This suits blinks too, because an eye stays
where it is. A pop on a different electrode each time has no fixed place.

**The learned denoiser** believes that noise is *whatever does not look like the EEG it was trained on*. It is a small
U-Net that looks at one electrode at a time, for two seconds. It comes in two versions. The *generic* one was trained on
EEGdenoiseNet and has never seen a flicker response. The *in-domain* one was trained on this dataset, using only people
outside the group it is tested on.

## What "calibration-free" means here, exactly

It is easy to cheat by accident, so here is the rule. A result only counts as calibration-free if nothing learned from
*labelled* data of the test person went into it.

- Borrowed templates are built from the other 34 people.
- Networks are trained on 25 to 28 people and tested on seven others. Each saved network carries a list of who was in its
  training data, and the runner stops with an error if it is asked to clean someone on that list.
- ICA does look at the test person's recordings, all of them, but never at which square they were looking at. In
  practice that means it needs a few minutes of wear before it starts working.
- Calibrated eTRCA is not calibration-free, and is not meant to be. It learns from five blocks of the person's own
  trials and is tested on the sixth. It is the bar the others are measured against. Its calibration trials get the same
  artifacts as its test trials, because a headset that is noisy in use was also noisy during calibration.

One of the [tests](../tests/test_evaluation_loso.py) replaces a person's whole recording with random noise and checks
that the model built *for* that person does not change at all.

## If you want to read further

- **The dataset.** Wang et al. 2017, [doi:10.1109/TNSRE.2016.2627556](https://doi.org/10.1109/TNSRE.2016.2627556).
  Thirty-five people, 40 targets, and the reason this field can compare notes at all.
- **CCA for SSVEP.** Lin et al. 2006, [doi:10.1109/TBME.2006.886577](https://doi.org/10.1109/TBME.2006.886577).
  Where decoding without calibration starts.
- **FBCCA.** Chen et al. 2015, [doi:10.1088/1741-2560/12/4/046008](https://doi.org/10.1088/1741-2560/12/4/046008).
  What the harmonics add.
- **TRCA.** Nakanishi et al. 2018, [doi:10.1109/TBME.2017.2694818](https://doi.org/10.1109/TBME.2017.2694818).
  The calibrated decoder used here.
- **TDCA.** Liu et al. 2021, [doi:10.1109/TNSRE.2021.3114340](https://doi.org/10.1109/TNSRE.2021.3114340). A step
  beyond TRCA. Its comparison uses the same nine electrodes, five bands and 0.14 s latency as this repo, which makes it
  the best place to check our numbers.
- **EEGdenoiseNet.** Zhang et al. 2021, [doi:10.1088/1741-2552/ac2bf8](https://doi.org/10.1088/1741-2552/ac2bf8).
  The blinks, the muscle noise, and the dB convention.
- **EEGNet.** Lawhern et al. 2018, [doi:10.1088/1741-2552/aace8c](https://doi.org/10.1088/1741-2552/aace8c), and its
  SSVEP version, Waytowich et al. 2018,
  [doi:10.1088/1741-2552/aae5d8](https://doi.org/10.1088/1741-2552/aae5d8).

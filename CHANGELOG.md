# Changelog

## 0.1.0 (December 2026)

First complete version. The protocol was written down before any code. This file lists where the build left that plan,
and why, so that nobody has to diff the two.

### Corrections: the plan was wrong

- **T7 and T8 were off by one.** The plan gave indices 24 and 32, counted from zero. Those are C5 and the left mastoid.
  T7 and T8 are 23 and 31. Every other channel index was right. Checked against the dataset's own `64-channels.loc`.
- **The mixture was quieter than its label.** The plan gave each of *m* artifacts in a mixture an SNR of
  `target + 10·log10(m)`. That is the right share when SNR is a ratio of powers. Here it is a ratio of RMS values, where
  the share is `5·log10(m)`, and with three artifacts the old rule would have made "−5 dB" really about −2.6 dB. Now each
  artifact gets an equal RMS and the sum is scaled to hit the target exactly.
- **The stand-in stimulus phases did not match the stimulus.** The plan stepped the phase along the rows of the array.
  The dataset steps it along the frequencies. The recordings settle it: 0.955 against 0.145 on a scale from 0 to 1 (see
  `results/dataset_checks.json`). Only the synthetic generator uses phases, so no real result depends on this.

### Added after seeing results

The main grid (denoisers, decoders, levels, windows) and its tests were fixed beforehand. These were not. Each one started
with a number that needed explaining, so read them as follow-ups and not as confirmations.

- **A second ICA (`ica_nopop`).** The planned rule "kurtosis above 10 means electrode pop" rejects nearly every
  component as soon as some trials are noisier than others. The planned version stays in, unchanged, as `ica`. The second
  one is the same decomposition without that rule. It is a diagnosis made after the fact and should be read that way.
- **Calibration or live?** (`ablation_where_to_denoise.csv`) Calibrated eTRCA did badly even on trials without muscle noise.
  So the noise, and the denoiser, were put in the calibration recordings only, in the live trials only, and in both. This
  was done at −5 dB first and then repeated at the other levels, to see whether the answer holds. It does.
- **Two simple fixes** (`ablation_simple_fixes.csv`). Would a low-pass filter and a volume control do what the network does?
- **What happens to the harmonics** (`ablation_harmonics_kept.csv`). FBCCA lost accuracy when clean signals went through a
  network. This measures how much of the response comes out the other end.
- **Borrowed templates learned from noisy recordings** (`ablation_xs_training.csv`). The plan listed this one as optional.

### Choices the plan left open

- SNR is measured after removing each channel's mean, for the EEG and for the artifact. A constant offset is neither.
- Muscle segments are scaled to unit RMS before the per-channel weights are applied.
- The denoising network adds its skip connections instead of concatenating them, and has one convolution per level on the
  way up. That gives 82,529 parameters. The plan said roughly 60,000, but the encoder it describes already has 50,592.
- Each network was trained on 30,000 segments for 15 epochs. The plan allowed up to 60,000. Validation error had
  levelled off by the end (see the history in `models/*.json`).
- When ICA leaves fewer independent signals than electrodes, CCA ignores the empty directions instead of correlating
  rounding noise with a sine.

### Built differently, same result

- The largest canonical correlation comes from the eigenvalues of a 9×9 matrix instead of an SVD. Same number to within
  rounding, about a third less time.
- Leave-one-subject-out templates are made by subtracting one person from a running total, so they are not cached on
  disk. A test checks that this equals never having added that person.
- `make smoke` writes to `results/smoke/`, so that a short test cannot overwrite the real headline.
- The Tsinghua download page is printed as an address and not fetched, because it serves archives and often refuses.
- Result files carry a fingerprint of the source code, for checkouts that are not git repositories.

### Can the numbers be reproduced?

Yes, down to the last trial, with one condition: one thread per process. The first check failed. It recomputed two people
and found 4 of 2,052 accuracies off by up to three trials. The code had not changed what it computes, but the check ran on
two threads and the benchmark on one. Adding numbers in another order changes the sixteenth digit, and ICA, which searches
for its answer step by step, can turn that into a different trial or two.

With one thread the same two people agree in all 2,052 conditions (`results/verification.json`). It also showed that subject
1, who runs first and alone to estimate the time, had been computed on two threads. That subject was computed again, which
moved five of its 1,026 accuracies, all of them TRCA after ICA at −10 dB. The benchmark, the side studies and the check now set
one thread before they start.

### Added on the side

- `--denoiser module:Class` runs a denoiser of your own through the grid (template in `examples/`).
- `scripts/verify_results.py` recomputes a few people from scratch and compares every accuracy with the published one.
- `results/signal_audit_default.csv`: the level each artifact really reached, and how far the signal still is from the
  original after filtering, with and without each denoiser.
- `results/breakdown_by_component.csv`: mixed trials with and without muscle noise.
- `scripts/run_ablations.py`: the follow-ups listed above, a comparison with published accuracies, the ICA thresholds, and
  the time one decision takes.

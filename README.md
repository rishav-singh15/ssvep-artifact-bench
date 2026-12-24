# Where denoising buys calibration-free SSVEP performance, and where it doesn't

**[Open the live app](https://ssvep-artifact-bench.streamlit.app)** to break a real EEG trial and watch the decoder change its mind. No install needed.

<!-- HEADLINE:START -->
**Headline.** With 0.6 s of EEG and mixed artifacts at −5 dB, the best denoiser for a decoder *calibrated on the wearer* (eTRCA) is a network trained on generic EEG, and it lifts accuracy from 13.7% to 29.2% (+15.5 points, 95% CI +12.6 to +18.6, Holm-adjusted p < 0.001). For a *calibration-free* decoder (FBCCA), the best one is a network trained on this dataset, and it does not clearly change accuracy: 12.9% to 13.6% (+0.7 points, 95% CI −0.3 to +1.6, Holm-adjusted p = 1). n = 35 people. Chance is 2.5%.
<!-- HEADLINE:END -->

![Change in accuracy with each denoiser, against artifact level, for three decoders](figures/headline_delta_vs_snr.png)

In this test, denoising does not stand in for calibration. It makes calibration worth having: at this noise level,
without a denoiser, 20 minutes of calibration buys nothing (13.7% against 12.9%). About two thirds of the gain comes
from cleaning the recordings the decoder *learned from*, which can be done offline. With a full second of EEG, FBCCA
gains as well, 26.0% to 32.1%, but eTRCA gains more, 27.3% to 49.5%.
<!-- facts: acc/etrca/none/mixed/-5/0.6, acc/fbcca/none/mixed/-5/0.6, acc/fbcca/none/mixed/-5/1,
     acc/fbcca/ld_indomain/mixed/-5/1, acc/etrca/none/mixed/-5/1, acc/etrca/ld_edn/mixed/-5/1 -->

## Why

Dry EEG electrodes make a brain–computer interface wearable, and they make its signal messy: blinks, jaw clenches,
electrodes that lose contact, slow drift. The people who would rely on such a headset cannot be asked to recalibrate it
every time it slips. So can cleaning up the signal stand in for calibration? Public data can answer at least part of that.

The question matters for dry-electrode assistive BCIs in general. Nothing here tests a particular product.

## What was done

Thirty-five people looked at 40 flickering targets while a lab recorded their EEG
([Wang et al. 2017](https://doi.org/10.1109/TNSRE.2016.2627556)). This repo adds artifacts to those recordings at a known
level, cleans them up in several ways, and counts how often each decoder still finds the right target.

```mermaid
flowchart LR
  A[clean trial] --> B[add artifacts<br/>at a set level]
  B --> C[denoise]
  C --> D[five band-pass<br/>filters]
  D --> E[cut the<br/>decision window]
  E --> F[decode<br/>1 of 40]
```

| | |
|---|---|
| **Artifacts** | blinks and muscle noise (real segments from [EEGdenoiseNet](https://doi.org/10.1088/1741-2552/ac2bf8)), electrode pops, slow drift, and a mixture |
| **Levels** | +5, 0, −5 and −10 dB as a ratio of RMS amplitudes. At −5 dB the artifact is 3.2 times as large as the EEG. |
| **Decision windows** | 0.2 to 1.0 s |
| **Denoisers** | none; regression on frontal electrodes; ICA; a learned network trained on generic EEG; the same network trained on this dataset |
| **Decoders that need nothing from the wearer** | CCA, FBCCA, eTRCA with other people's templates, a compact CNN |
| **Decoders calibrated on the wearer** | TRCA and eTRCA, on five blocks of 40 trials, tested on the sixth |

The calibrated decoders are tested on recordings they have not seen. Everything else that is trained is tested on *people* it
has not seen, and the runner stops if that rule is broken. New to all this?
[From a flickering square to an answer](docs/how-it-works.md) explains the pieces without assuming any background.

## What came out

![Every remedy side by side](figures/ways_back.png)

- **Much of the harm is done during calibration.** Denoise only the calibration recordings, and calibrated eTRCA goes
  from 13.7% to 23.8%. Denoise only the live signal, the part that has to run on the headset, and it reaches 19.5%. Both
  together: 29.2%. The order is the same at every noise level tested.
- **A quiet calibration rescues the quiet moments, and only those.** After a calibration without artifacts, eTRCA gets
  76.8% of the live trials without muscle noise right, instead of 21.8%. On trials with muscle noise nothing changes
  (10.4% and 10.2%).
- **Two lines of code get most of the way.** A 30 Hz low-pass filter plus scaling every trial to the same loudness
  reaches 25.9%, about four fifths of the network's gain. A learned denoiser should be measured against that, and not
  only against doing nothing.
- **Calibration-free decoding can gain too, by a different route.** eTRCA templates borrowed from other people reach
  22.2% if they are learned from noisy recordings that went through the same denoiser. Learned from clean recordings,
  they stop at 16.5%.
- **One bad electrode splits the decoders.** A pop on one random electrode at 0 dB takes FBCCA from 34.5% to 32.6%, and
  calibrated eTRCA from 85.7% to 42.7%.
- **Drift and blinks hardly matter,** because every decoder starts by filtering out what is below 6 Hz. Muscle noise is
  the hard one.
- **ICA and frontal regression did not help.** With the rules planned in advance, ICA threw out so much brain signal
  along with the noise that calibrated eTRCA fell to 4.3%.
<!-- facts: where/noisy/noisy/0.6, where/ld_edn/noisy/0.6, where/noisy/ld_edn/0.6, where/ld_edn/ld_edn/0.6,
     where_split/-5/clean/noisy/0.6/without_muscle, where_split/-5/noisy/noisy/0.6/without_muscle,
     where_split/-5/clean/noisy/0.6/with_muscle, where_split/-5/noisy/noisy/0.6/with_muscle,
     simple/etrca/lowpass_30+unit_rms/0.6, xs_training/ld_edn/same/0.6, xs_training/ld_edn/clean/0.6,
     acc/fbcca/none/clean/inf/0.6, acc/fbcca/none/pop/0/0.6, acc/etrca/none/clean/inf/0.6,
     acc/etrca/none/pop/0/0.6, acc/etrca/ica/mixed/-5/0.6 -->

The reasoning, the surprises and the doubts are in [docs/findings.md](docs/findings.md). To poke at it yourself, run the app:
it lets you add an artifact to a real trial and watch the decoder change its mind.

![Accuracy with one kind of artifact at a time](figures/artifact_type_ablation.png)

*One artifact at a time, at 0 dB and 1 s. Bars are without a denoiser, markers with one, lines are 95% intervals over people.*

<details>
<summary>Accuracy (%) of every denoiser at 0.6 s, for three decoders and all levels</summary>

<!-- TABLE:START -->
| Decoder | Denoiser | clean | +5 dB | 0 dB | −5 dB | −10 dB |
|---|---|---:|---:|---:|---:|---:|
| FBCCA | No denoiser | **34.5** | **26.7** | 18.3 | 12.9 | **12.0** |
|  | Frontal regression | 30.7 | 24.5 | 17.0 | 12.2 | 11.3 |
|  | ICA, planned rules | 25.7 | 19.9 | 9.7 | 4.7 | 3.3 |
|  | ICA, no pop rule | 32.5 | 25.6 | 18.0 | 13.0 | 11.5 |
|  | Learned, generic | 25.9 | 22.5 | 17.1 | 12.6 | 10.5 |
|  | Learned, in-domain | 30.0 | 25.1 | **18.4** | **13.6** | 11.2 |
| eTRCA, other people's templates | No denoiser | **41.3** | 35.0 | 23.1 | 14.5 | 11.1 |
|  | Frontal regression | 37.7 | 33.6 | 22.0 | 14.2 | 11.6 |
|  | ICA, planned rules | 36.7 | 33.0 | 12.9 | 4.9 | 3.7 |
|  | ICA, no pop rule | 39.8 | 34.6 | 22.9 | 14.8 | 12.7 |
|  | Learned, generic | 40.2 | 34.8 | 24.9 | 16.5 | 11.6 |
|  | Learned, in-domain | 40.5 | **35.2** | **25.2** | **16.7** | **12.8** |
| eTRCA, calibrated | No denoiser | **85.7** | 68.5 | 41.5 | 13.7 | 4.3 |
|  | Frontal regression | 78.0 | 65.0 | 38.8 | 11.9 | 4.3 |
|  | ICA, planned rules | 74.2 | 58.9 | 26.9 | 4.3 | 2.9 |
|  | ICA, no pop rule | 84.6 | 67.8 | 41.8 | 14.1 | 4.4 |
|  | Learned, generic | 84.2 | **73.6** | **57.3** | **29.2** | 8.3 |
|  | Learned, in-domain | 83.9 | 72.3 | 54.4 | 27.5 | **8.8** |
<!-- TABLE:END -->

Bold marks the best value for that decoder and level. Intervals, other windows and tests are in `results/`.

</details>

<details>
<summary>Accuracy against window length, and information transfer rate</summary>

![Accuracy against window length, clean and at −5 dB](figures/acc_vs_window.png)

![Information transfer rate for four pipelines](figures/itr_heatmaps.png)

The rate counts half a second for moving the eyes, and is worked out per person before averaging.

</details>

## Does the code agree with the literature?

On clean recordings it should, or nothing above means anything. Liu et al.
([2021](https://doi.org/10.1109/TNSRE.2021.3114340)) report calibrated eTRCA on this dataset with the same nine
electrodes, five sub-bands and visual latency as here: 0.794 at 0.5 s and 0.936 at 1 s. This code gets 81.1% and 94.3%.
FBCCA gets 67.4% at 1 s. That is inside the range fixed in advance (0.65 to 0.93), but near the bottom of it.
<!-- facts: sanity/etrca/0.5, sanity/etrca/1, sanity/fbcca/1 -->

![Clean accuracy of all six decoders against window length](figures/sanity_clean.png)

## How fast is it?

One decision with one second of EEG, on a single core of the server that ran the benchmark:

<!-- LATENCY:START -->
| Step | Median, ms |
|---|---:|
| Denoise: ICA projection | 0.02 |
| Denoise: learned network, 9 channels | 5.55 |
| Denoise: regression | 0.05 |
| Filter bank, 5 bands | 2.61 |
| Decode: FBCCA, 1 s | 1.51 |
| Decode: eTRCA, 1 s | 1.95 |
<!-- LATENCY:END -->

This is Python on a data-centre processor. It shows which steps are cheap next to the others. What a headset would need is a
separate question.

## Run it yourself

Python 3.11. The test run makes its own signals, needs no download, and takes less than a minute.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
make smoke
```

The real thing downloads 3.7 GB, keeps 0.8 GB, and takes about two hours on two CPU cores, plus one if you retrain the
networks:

```bash
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu   # for the learned parts
python scripts/download_data.py --dataset all
python scripts/train_denoiser.py --variant all          # optional, the trained networks are in models/
python scripts/run_benchmark.py --config configs/default.yaml
python scripts/run_stats.py && python scripts/run_ablations.py
python scripts/make_figures.py --all --readme
streamlit run streamlit_app.py
```

`configs/quick.yaml` is the short version: ten people, three windows, a few minutes. `make help` lists the shortcuts.
`pytest -q` runs the fast tests, and `pytest -m real` compares the clean accuracies with published ones.

### Put your own denoiser through it

Write a class with a `fit(X)` and a `transform(X)`. It gets 16 raw channels and never a label, and it hands back the nine
channels that are decoded. [`examples/my_denoiser.py`](examples/my_denoiser.py) is a complete one, in a dozen lines:

```bash
cd examples
python ../scripts/run_benchmark.py --config ../configs/quick.yaml --output-dir ../results/mine \
    --denoiser my_denoiser:LowPass
```

It then runs beside the others, on the same trials with the same artifacts.

### Where things are

| Folder | What is in it |
|---|---|
| `results/` | every number quoted here: accuracy per person and condition, tests, side studies, and a record of the run. The single-trial predictions (42 MB) are left out; `run_benchmark.py` writes them again. |
| `docs/` | [how it works](docs/how-it-works.md) and [what came out, and why I think so](docs/findings.md) |
| `ssvep_bench/` | the library: artifacts, denoisers, decoders, evaluation |
| `scripts/` | the steps above, and `verify_results.py`, which recomputes a few people and compares |
| `app/`, `sample/` | the Streamlit app and the two short recordings it plays with |
| `models/` | the six trained denoising networks, 0.3 MB each, with a list of who they learned from |
| `data/README_DATA.md` | sources, licences and quirks of the data |
| `CHANGELOG.md` | where the build left the original plan, and why |

## Limits

- **The artifacts are simulated.** They are added to wet-electrode recordings. Noise from real dry electrodes comes and
  goes, changes the signal instead of only adding to it, and may rank these remedies differently.
- **The learned denoisers trained on the same kinds of artifact they are tested on,** though never on the same segments or
  the same people. On noise of a new kind they are likely to do worse.
- **The generic network never saw a flicker response.** It trained on ordinary EEG and takes the edge off the harmonics,
  which costs FBCCA accuracy when there is little noise.
- **The mixture is a recipe.** Drift always, muscle noise in 70% of trials, blinks in 50%, pops in 20%. Another recipe gives
  other numbers.
- **"Clean" is relative.** About one trial in a hundred is more than five times as loud as that person's usual trial, and
  was left in. A 50 Hz notch filter ran during recording.
- **Frontal regression removes some brain signal too,** because there is no eye electrode in this dataset and frontal EEG has
  to stand in for one. The blinks here are also an easy case for it: one pattern, no delay between electrodes.
- **ICA needs a few minutes of recording from the wearer** before it can start. It sees no labels, so it counts as
  calibration-free, but it is not instant.
- **People were told where to look, and nobody got feedback.** Online use is different. And these are 35 healthy people
  between 17 and 34, not the people such a system would be for.
- **Eye movements may be signal, not noise.** Some commercial systems read them on purpose. For those, removing blinks and
  saccades would remove what they work with.
- **Each network was trained once.** The intervals cover differences between people and between artifact draws. They do not
  cover the luck of a training run, so a point or two between the two networks means little.
- **Some side studies came after the first results:** the ICA version without the pop rule, the simple fixes, and the split
  between calibration and live signal. The main grid and its tests were fixed beforehand. [CHANGELOG.md](CHANGELOG.md) says
  which is which.

## What is new here, and what isn't

The decoders are other people's work, and comparing them on this dataset has been done before. What this repo adds is a
combination: artifacts of the kind dry electrodes suffer from, at a controlled level, on top of real SSVEP recordings; every
denoiser crossed with every decoder, window and level; and strict separation of people for everything that is learned.

## References

- Wang Y, Chen X, Gao X, Gao S (2017). A Benchmark Dataset for SSVEP-Based Brain–Computer Interfaces. *IEEE TNSRE*
  25(10):1746–1752. [doi:10.1109/TNSRE.2016.2627556](https://doi.org/10.1109/TNSRE.2016.2627556)
- Zhang H, Zhao M, Wei C, Mantini D, Li Z, Liu Q (2021). EEGdenoiseNet: a benchmark dataset for deep learning solutions of
  EEG denoising. *J. Neural Eng.* 18:056057. [doi:10.1088/1741-2552/ac2bf8](https://doi.org/10.1088/1741-2552/ac2bf8)
- Lin Z, Zhang C, Wu W, Gao X (2006). Frequency recognition based on canonical correlation analysis for SSVEP-based BCIs.
  *IEEE TBME* 53(12):2610–2614. [doi:10.1109/TBME.2006.886577](https://doi.org/10.1109/TBME.2006.886577)
- Chen X, Wang Y, Gao S, Jung T-P, Gao X (2015). Filter bank canonical correlation analysis for implementing a high-speed
  SSVEP-based brain–computer interface. *J. Neural Eng.* 12:046008.
  [doi:10.1088/1741-2560/12/4/046008](https://doi.org/10.1088/1741-2560/12/4/046008)
- Nakanishi M, Wang Y, Chen X, Wang Y-T, Gao X, Jung T-P (2018). Enhancing detection of SSVEPs for a high-speed brain speller
  using task-related component analysis. *IEEE TBME* 65(1):104–112.
  [doi:10.1109/TBME.2017.2694818](https://doi.org/10.1109/TBME.2017.2694818)
- Liu B, Chen X, Shi N, Wang Y, Gao S, Gao X (2021). Improving the performance of individually calibrated SSVEP-BCI by
  task-discriminant component analysis. *IEEE TNSRE* 29:1998–2007.
  [doi:10.1109/TNSRE.2021.3114340](https://doi.org/10.1109/TNSRE.2021.3114340)
- Liu B, Huang X, Wang Y, Chen X, Gao X (2020). BETA: a large benchmark database toward SSVEP-BCI application. *Front.
  Neurosci.* 14:627. [doi:10.3389/fnins.2020.00627](https://doi.org/10.3389/fnins.2020.00627) (wide-band SNR)
- Lawhern VJ et al. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces.
  *J. Neural Eng.* 15:056013. [doi:10.1088/1741-2552/aace8c](https://doi.org/10.1088/1741-2552/aace8c)
- Waytowich N et al. (2018). Compact convolutional neural networks for classification of asynchronous steady-state visual
  evoked potentials. *J. Neural Eng.* 15:066031.
  [doi:10.1088/1741-2552/aae5d8](https://doi.org/10.1088/1741-2552/aae5d8)
- Wolpaw JR et al. (2002). Brain–computer interfaces for communication and control. *Clin. Neurophysiol.* 113:767–791.
  [doi:10.1016/S1388-2457(02)00057-3](https://doi.org/10.1016/S1388-2457%2802%2900057-3)
- Hyvärinen A, Oja E (2000). Independent component analysis: algorithms and applications. *Neural Networks* 13:411–430.
  [doi:10.1016/S0893-6080(00)00026-5](https://doi.org/10.1016/S0893-6080%2800%2900026-5)

## Author

Rishav Singh, [github.com/rishav-singh15](https://github.com/rishav-singh15). MIT licence for the code. The two sample
recordings in `sample/` come from the Tsinghua dataset (CC BY 4.0) and the artifact snippets from EEGdenoiseNet (MIT).

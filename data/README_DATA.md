# Where the data comes from

Nothing in this folder is committed except this file. `python scripts/download_data.py --dataset all` fills it.

```
data/raw/benchmark/       S1.mat ... S35.mat, Readme.txt, Sub_info.txt, 64-channels.loc
data/raw/eegdenoisenet/   EEG_all_epochs.npy, EOG_all_epochs.npy, EMG_all_epochs.npy
data/cache/benchmark/     S01.npz ... S35.npz   what the experiments actually read
data/cache/cnn/           trained CNN weights, one per fold and window
```

If a download is blocked, put the files in the folders above by hand. The pipeline runs on whatever subjects it finds,
from five upwards. Without EEGdenoiseNet it falls back to made-up blinks and muscle noise, and every result file then
says `artifact_source: synthetic`.

## The Tsinghua SSVEP benchmark

- **Paper:** Wang Y, Chen X, Gao X, Gao S (2017). A Benchmark Dataset for SSVEP-Based Brain–Computer Interfaces.
  *IEEE Trans. Neural Syst. Rehabil. Eng.* 25(10):1746–1752.
  [doi:10.1109/TNSRE.2016.2627556](https://doi.org/10.1109/TNSRE.2016.2627556)
- **Files:** the copy on [Zenodo](https://zenodo.org/records/14865172) that MOABB uses. Each file is checked against its
  published MD5.
- **Licence:** CC BY 4.0, as stated on the Zenodo record. `sample/sample_trials.npz` contains two subjects' data,
  cropped and rounded, under the same licence.
- **What is in it:** 35 healthy people, 40 targets, 6 blocks. 64 electrodes, stored at 250 Hz, 6 s per trial: 0.5 s
  before the flicker, 5 s of flicker, 0.5 s after.
- **What is kept:** 16 electrodes. Nine over visual cortex for decoding (Pz, PO5, PO3, POz, PO4, PO6, O1, Oz, O2), five
  above the eyes to catch blinks (Fp1, Fpz, Fp2, AF3, AF4), and T7 and T8 for ICA. A 106 MB file becomes 23 MB.

Things to know before trusting it too much:

- **A 50 Hz notch filter ran during recording.** The dataset's own readme says so, and the spectrum shows it: power at
  50 Hz is 9.3 dB below its neighbours at 45 and 55 Hz. No second notch is applied here.
- **The reference is the vertex (Cz).** No re-referencing is done.
- **"Clean" is relative.** People were asked not to blink during the flicker, and most of the time they managed. Still,
  82 of the 8400 trials are more than five times as loud as that person's usual trial, spread over nine people. They
  are left in.
- **The stimulus phases are not in the Zenodo copy.** They follow the design described by MOABB (every 0.2 Hz step adds
  a quarter turn), and the recordings agree. If the phases follow that order, one visual delay explains 40 targets with a
  fit of 0.955 out of 1. Only the synthetic generator uses them.

`python scripts/check_dataset.py` recomputes the numbers in this section and writes them to
`results/dataset_checks.json`.

## EEGdenoiseNet

- **Paper:** Zhang H, Zhao M, Wei C, Mantini D, Li Z, Liu Q (2021). EEGdenoiseNet: a benchmark dataset for deep learning
  solutions of EEG denoising. *J. Neural Eng.* 18:056057.
  [doi:10.1088/1741-2552/ac2bf8](https://doi.org/10.1088/1741-2552/ac2bf8)
- **Files:** [github.com/ncclabsustech/EEGdenoiseNet](https://github.com/ncclabsustech/EEGdenoiseNet), folder `data/`.
- **Licence:** MIT (checked in the repository on 2026-12-23).
- **What is in it:** 4514 segments of clean EEG, 3400 of eye movements and 5598 of facial muscle activity, two seconds
  each at 256 Hz. Resampled here to 250 Hz.
- **How it is split:** 70% train, 15% validation, 15% test, by segment, with a fixed seed. Networks learn from the train
  part. Everything a decoder is scored on uses the test part.
- **Worth knowing:** muscle segments differ in amplitude by a factor of about 200 between the quietest and the loudest
  percent. Each one is scaled to the same size before use, or a few loud ones would decide every result.

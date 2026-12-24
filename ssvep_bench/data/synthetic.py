"""A synthetic stand-in with the shape of the real data.

It exists so that the tests and `make smoke` run without a download. It has the ingredients the decoders care
about (harmonics, a visual latency, 1/f noise, alpha bursts, a phase that differs between people) and none of
the ones that make EEG hard. Good numbers here prove that the code works, not that the method does.
"""

from __future__ import annotations

import numpy as np

from ..config import FREQS, FS, LATENCY_S, N_OCC, N_SAMPLES, N_TARGETS, ONSET_SAMPLE, PHASES

_N_CH = 16
_N_HARM = 3


def _pink(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Noise with a 1/f power spectrum along the last axis and unit variance."""
    n = shape[-1]
    spectrum = np.fft.rfft(rng.standard_normal(shape), axis=-1)
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    out = np.fft.irfft(spectrum / np.sqrt(f), n=n, axis=-1)
    return out / out.std(axis=-1, keepdims=True)


def _alpha_bursts(rng: np.random.Generator, n_trials: int, n: int) -> np.ndarray:
    """10 Hz oscillation that swells and fades at random moments: (n_trials, n)."""
    t = np.arange(n) / FS
    centre = rng.uniform(0, n / FS, (n_trials, 1))
    width = rng.uniform(0.3, 0.8, (n_trials, 1))
    phase = rng.uniform(0, 2 * np.pi, (n_trials, 1))
    return np.exp(-0.5 * ((t - centre) / width) ** 2) * np.sin(2 * np.pi * 10.0 * t + phase)


def make_synthetic_benchmark(
    n_subjects: int = 6, n_blocks: int = 6, fs: int = FS, seed: int = 0
) -> dict[int, np.ndarray]:
    """Return {subject id: float32 array of shape (16, 1500, 40, n_blocks)}, channels in `KEEP_CH` order.

    Per-subject SNR is drawn from U(-12, -6) dB: evoked power against noise power on the occipital channels,
    all frequencies counted.
    """
    if fs != FS:
        raise ValueError(f"the synthetic benchmark is only defined at {FS} Hz")
    t = np.arange(N_SAMPLES) / fs
    onset = ONSET_SAMPLE / fs + LATENCY_S  # the brain starts to follow 0.14 s after the flicker does
    on = t >= onset
    harmonics = np.arange(1, _N_HARM + 1)

    out: dict[int, np.ndarray] = {}
    for s in range(1, n_subjects + 1):
        rng = np.random.default_rng([seed, s])
        # Strong over visual cortex, close to nothing at the front and sides.
        gain = np.concatenate([rng.uniform(0.6, 1.0, N_OCC), rng.uniform(0.0, 0.05, _N_CH - N_OCC)])
        # A phase offset per subject, channel and harmonic. This is what a template borrowed from other people
        # gets wrong.
        theta = rng.normal(0, 0.6, (_N_CH, _N_HARM)) + rng.normal(0, 0.5, (1, _N_HARM))

        arg = 2 * np.pi * harmonics[:, None, None] * FREQS[None, :, None] * (t - onset)  # (h, k, t)
        arg = arg + PHASES[None, :, None]
        evoked = np.einsum("c,h,chkt->ckt", gain, 1.0 / harmonics, np.sin(arg[None] + theta[:, :, None, None]))
        evoked *= on

        noise = _pink(rng, (_N_CH, N_TARGETS, n_blocks, N_SAMPLES))
        alpha = _alpha_bursts(rng, N_TARGETS * n_blocks, N_SAMPLES).reshape(N_TARGETS, n_blocks, N_SAMPLES)
        noise[:N_OCC] += 0.8 * alpha[None] * rng.uniform(0.7, 1.0, (N_OCC, 1, 1, 1))

        snr_db = rng.uniform(-12, -6)
        p_evoked = np.mean(evoked[:N_OCC][..., on] ** 2)
        p_noise = np.mean(noise[:N_OCC][..., on] ** 2)
        noise *= np.sqrt(p_evoked / (p_noise * 10 ** (snr_db / 10)))

        x = evoked[:, :, None, :] + noise  # (16, 40, blocks, 1500)
        x *= 6.0 / x[:N_OCC].std()  # microvolt-like, so plots look familiar
        out[s] = np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float32)
    return out

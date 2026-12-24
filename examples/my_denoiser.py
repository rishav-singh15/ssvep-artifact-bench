"""A template for testing a denoiser of your own.

    cd examples
    python ../scripts/run_benchmark.py --config ../configs/quick.yaml --denoiser my_denoiser:LowPass

It has to offer two methods. `fit` gets every noisy trial of the person under test, without labels. `transform`
gets trials and returns the nine decoding channels. This one is a plain 30 Hz low-pass filter, which is a more
serious competitor than it looks (see docs/findings.md).
"""

import numpy as np
from scipy import signal


class LowPass:
    name = "lowpass"

    def __init__(self, cutoff_hz: float = 30.0) -> None:
        self.sos = signal.butter(4, cutoff_hz, btype="lowpass", fs=250, output="sos")

    def fit(self, X_unlabelled: np.ndarray) -> "LowPass":
        """X_unlabelled: (trials, 16 channels, 350 samples) in microvolts, 1.4 s at 250 Hz."""
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """(trials, 16, 350) -> (trials, 9, 350). Channels 0-8 are the ones that get decoded."""
        return signal.sosfiltfilt(self.sos, X[:, :9], axis=-1)

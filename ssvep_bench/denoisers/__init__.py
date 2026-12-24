"""Denoisers by name."""

from __future__ import annotations

import importlib
from pathlib import Path

from .base import Denoiser, NoDenoiser
from .ica import ICADenoiser
from .regression import RegressionDenoiser

__all__ = ["Denoiser", "ICADenoiser", "NoDenoiser", "RegressionDenoiser", "make_denoiser"]


def make_denoiser(name: str, *, test_subject: int = -1, models_dir: Path | None = None, seed: int = 0) -> Denoiser:
    """Create the denoiser for one test subject.

    For the learned ones this picks the network that has never seen the subject, and checks it. A name of the form
    "module:Class" imports that class and calls it without arguments, which is how to bring your own.
    """
    if ":" in name:
        module, _, attribute = name.partition(":")
        made = getattr(importlib.import_module(module), attribute)()
        if not (hasattr(made, "fit") and hasattr(made, "transform")):
            raise TypeError(f"{name} needs a fit(X) and a transform(X)")
        return made
    if name == "none":
        return NoDenoiser()
    if name == "regression":
        return RegressionDenoiser()
    if name == "ica":
        return ICADenoiser(seed=seed)
    if name == "ica_nopop":
        return ICADenoiser(seed=seed, use_pop_rule=False)
    if name in ("ld_edn", "ld_indomain"):
        from .learned import LearnedDenoiser, assert_no_leakage, find_model

        path = find_model(name, test_subject, Path(models_dir or "models"))
        if path is None:
            raise FileNotFoundError(f"no trained {name} model for subject {test_subject} in {models_dir}")
        model = LearnedDenoiser(path, variant=name)
        assert_no_leakage(model, test_subject)
        return model
    raise ValueError(f"unknown denoiser {name!r}")

"""Decoders by name. The CNN is imported only when asked for, because it needs torch."""

from __future__ import annotations

from typing import Any

from .cca import CCADecoder, FBCCADecoder
from .trca import CrossSubjectETRCA, TRCADecoder

CALIBRATION_FREE: tuple[str, ...] = ("cca", "fbcca", "xs_etrca", "cnn")
CALIBRATED: tuple[str, ...] = ("trca", "etrca")


def make_decoder(name: str, **kwargs: Any):
    """Create a decoder from its name in the configs."""
    if name == "cca":
        return CCADecoder()
    if name == "fbcca":
        return FBCCADecoder()
    if name in ("trca", "etrca"):
        return TRCADecoder(ensemble=name == "etrca", **kwargs)
    if name == "xs_etrca":
        return CrossSubjectETRCA(**kwargs)
    if name == "cnn":
        from .cnn import CNNDecoder

        return CNNDecoder(**kwargs)
    raise ValueError(f"unknown decoder {name!r}")

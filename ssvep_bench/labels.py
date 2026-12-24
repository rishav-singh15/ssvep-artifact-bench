"""Names and colours that figures and app share, so a denoiser looks the same wherever it turns up.

Three hues, one per idea: regression, ICA, learned. The two ICA versions and the two learned networks are told
apart by a filled or an open marker and by the line, never by colour alone.
"""

from __future__ import annotations

DECODER: dict[str, str] = {
    "cca": "CCA",
    "fbcca": "FBCCA",
    "xs_etrca": "eTRCA, other people's templates",
    "cnn": "CNN, trained on other people",
    "trca": "TRCA, calibrated",
    "etrca": "eTRCA, calibrated",
}
DENOISER: dict[str, str] = {
    "none": "No denoiser",
    "regression": "Frontal regression",
    "ica": "ICA, planned rules",
    "ica_nopop": "ICA, no pop rule",
    "ld_edn": "Learned, generic",
    "ld_indomain": "Learned, in-domain",
}
DENOISER_PLAIN: dict[str, str] = {  # for a sentence, where the short label would puzzle a newcomer
    "none": "no denoiser",
    "regression": "regression on frontal electrodes",
    "ica": "ICA with the planned rules",
    "ica_nopop": "ICA without the pop rule",
    "ld_edn": "a network trained on generic EEG",
    "ld_indomain": "a network trained on this dataset",
}
ARTIFACT: dict[str, str] = {
    "clean": "None (clean)",
    "drift": "Drift",
    "eog": "Blinks",
    "pop": "Electrode pops",
    "emg": "Muscle",
    "mixed": "Mixed",
}

INK, MUTED, GRID, SURFACE = "#191919", "#6B6B6B", "#E4E4E4", "#FFFFFF"
BLUE, ORANGE, AQUA = "#257DE0", "#F47230", "#00B894"

# colour, dash (matplotlib / plotly), marker (matplotlib / plotly), filled?
STYLE: dict[str, dict] = {
    "none": {"color": MUTED, "dash": (0, (4, 2)), "pdash": "dash", "marker": "D", "pmarker": "diamond", "filled": True},
    "regression": {"color": AQUA, "dash": "-", "pdash": "solid", "marker": "^", "pmarker": "triangle-up", "filled": True},
    "ica": {"color": ORANGE, "dash": "-", "pdash": "solid", "marker": "s", "pmarker": "square", "filled": True},
    "ica_nopop": {"color": ORANGE, "dash": (0, (2, 1.5)), "pdash": "dot", "marker": "s", "pmarker": "square-open", "filled": False},
    "ld_edn": {"color": BLUE, "dash": (0, (2, 1.5)), "pdash": "dot", "marker": "o", "pmarker": "circle-open", "filled": False},
    "ld_indomain": {"color": BLUE, "dash": "-", "pdash": "solid", "marker": "o", "pmarker": "circle", "filled": True},
}  # fmt: skip


_OWN = {"color": "#6A4CE2", "dash": "-", "pdash": "solid", "marker": "P", "pmarker": "cross", "filled": True}


def denoiser_label(name: str) -> str:
    """The readable name; for "module:Class" simply the class."""
    return DENOISER.get(name, name.rpartition(":")[2])


def denoiser_style(name: str) -> dict:
    return STYLE.get(name, _OWN)


def in_order(names) -> list[str]:
    """The known denoisers in their usual order, then anybody's own."""
    names = set(names)
    return [n for n in DENOISER if n in names] + sorted(names - set(DENOISER))


def snr_label(snr_db: float) -> str:
    """'-5 dB', or 'clean' for no artifact. Uses a real minus sign."""
    if snr_db == float("inf"):
        return "clean"
    return f"{snr_db:+g} dB".replace("-", "−").replace("+0 dB", "0 dB")

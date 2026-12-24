"""One trial, live: add an artifact, clean it (or not), and see which target the decoder picks."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.data_access import load_npz, load_sample, load_snippets
from app.files import DEMO_LD_LEVELS, DEMO_SEED
from app.theme import style
from ssvep_bench.config import FREQS, FS, OCC_IDX, OZ, PAD
from ssvep_bench.data.artifacts import inject, realised_snr_db, trial_rng
from ssvep_bench.decoders.cca import band_correlations, fuse_fbcca
from ssvep_bench.denoisers.regression import RegressionDenoiser
from ssvep_bench.labels import ARTIFACT, BLUE, DENOISER, MUTED, ORANGE, snr_label
from ssvep_bench.preprocessing import apply_filter_bank, crop_window, design_filter_bank


@st.cache_resource
def _filter_bank():
    return design_filter_bank()


def make_noisy(x: np.ndarray, subject: int, block: int, target: int, kind: str, snr: float, rep: int) -> np.ndarray:
    """The same injector as the benchmark, drawing from the 200 snippets that ship with the app."""
    return inject(x, kind, snr, load_snippets(), trial_rng(DEMO_SEED, subject, block, target, snr, rep, kind))[0]


def clean(noisy: np.ndarray, denoiser: str, i: int, target: int, kind: str, snr: float) -> np.ndarray:
    """(16, 350) -> (9, 350). ICA and the network are looked up, not fitted here."""
    if denoiser == "regression":
        return RegressionDenoiser().transform(noisy[None])[0]
    if denoiser == "ica_nopop":
        store = load_npz("ica_unmixing.npz")
        j = store["conditions"].tolist().index(f"{kind}|{snr:g}")
        return store["projection"][i, j] @ (noisy - noisy.mean(axis=-1, keepdims=True))
    if denoiser == "ld_indomain":
        return load_npz("ld_outputs.npz")["outputs"][i, target, DEMO_LD_LEVELS.index(snr)].astype(np.float64)
    return noisy[OCC_IDX]


def fbcca_scores(x: np.ndarray, window: float) -> np.ndarray:
    """(9, 350) -> 40 scores."""
    bands = apply_filter_bank(x[None], _filter_bank())
    return fuse_fbcca(band_correlations(crop_window(bands, window)))[0]


def render() -> None:
    st.title("Break a trial yourself")
    sample = load_sample()
    X, subjects, block = sample["X"], sample["subjects"], int(sample["block"])
    notes = [str(n) for n in sample["notes"]]
    st.write(
        "This is a real recording: someone looking at one of 40 flickering squares. Pick an artifact, watch it land "
        "on the electrode over visual cortex, and see whether FBCCA still finds the right square. Nothing is "
        "calibrated here."
    )

    a, b, c = st.columns(3)
    i = a.selectbox("Person", range(len(subjects)), format_func=lambda k: f"Subject {subjects[k]} ({notes[k]})")
    target = b.selectbox(
        "Square they looked at", np.argsort(FREQS).tolist(), index=13, format_func=lambda k: f"{FREQS[k]:.1f} Hz"
    )
    window = c.select_slider("Decision window (s)", [0.2, 0.4, 0.6, 0.8, 1.0], value=1.0)
    a, b, c = st.columns(3)
    kind = a.selectbox("Artifact", ["emg", "mixed", "pop", "eog", "drift", "clean"], format_func=ARTIFACT.get)
    snr = b.select_slider(
        "Level (further right is worse)", [5.0, 0.0, -5.0], value=0.0, format_func=snr_label, disabled=kind == "clean"
    )
    options = ["none", "regression"]
    if load_npz("ica_unmixing.npz") and kind != "clean":
        options.append("ica_nopop")
    if load_npz("ld_outputs.npz") and kind == "mixed":
        options.append("ld_indomain")
    denoiser = c.selectbox(
        "Denoiser", options, format_func=DENOISER.get,
        help="The learned network's output is stored for the mixed artifact only, because the app does not carry "
             "PyTorch. ICA was fitted beforehand on this person's whole noisy session.",
    )  # fmt: skip
    redraw_ok = denoiser != "ld_indomain" and kind != "clean"
    rep = st.session_state.setdefault("rep", 0)
    if st.button("Draw another artifact", disabled=not redraw_ok):
        st.session_state["rep"] = rep = rep + 1
    rep = rep if redraw_ok else 0

    x = X[i, target]
    noisy = x if kind == "clean" else make_noisy(x, int(subjects[i]), block, target, kind, snr, rep)
    cleaned = clean(noisy, denoiser, i, target, kind, snr)
    scores = fbcca_scores(cleaned, window)
    pick = int(scores.argmax())
    order = np.argsort(FREQS)

    left, right = st.columns([3, 2])
    t = (np.arange(x.shape[1]) - PAD) / FS
    centre = lambda v: v - v.mean()  # noqa: E731
    fig = go.Figure()
    fig.add_vrect(x0=0, x1=window, fillcolor=MUTED, opacity=0.10, line_width=0)
    if kind != "clean":
        fig.add_scatter(x=t, y=centre(noisy[OZ]), name="With artifact", line=dict(color=ORANGE, width=1.5))
    if denoiser != "none":
        fig.add_scatter(x=t, y=centre(cleaned[OZ]), name="After denoising", line=dict(color=BLUE, width=2))
    fig.add_scatter(x=t, y=centre(x[OZ]), name="As recorded", line=dict(color=MUTED, width=1.5))
    style(fig, 380, hovermode="x unified")
    fig.update_xaxes(title="Time into the decision window (s)")
    fig.update_yaxes(title="Oz (µV)")
    left.plotly_chart(fig, width="stretch", key="trace")
    left.caption("The shaded part is all the decoder gets.")

    colours = [BLUE if k == target else (ORANGE if k == pick else "#C9C9C9") for k in order]
    bars = go.Figure(
        go.Bar(x=FREQS[order], y=scores[order], marker_color=colours, width=0.14,
               hovertemplate="%{x:.1f} Hz: %{y:.2f}<extra></extra>")
    )  # fmt: skip
    style(bars, 380, showlegend=False)
    bars.update_xaxes(title="Candidate frequency (Hz)")
    bars.update_yaxes(title="FBCCA score", rangemode="tozero")
    right.plotly_chart(bars, width="stretch", key="scores")
    right.caption("Blue is the square they looked at. An orange bar is a wrong answer that scored higher.")

    before = ""
    if kind != "clean":  # is the artifact to blame at all?
        was_right = int(fbcca_scores(x[OCC_IDX], window).argmax()) == target
        before = {
            (True, True): "",
            (True, False): " Without the artifact it was wrong. That is luck, and it happens with a single trial.",
            (False, True): " Without the artifact it was right.",
            (False, False): " It was wrong without the artifact, too.",
        }[pick == target, was_right]
    if pick == target:
        st.success(f"Right: {FREQS[pick]:.1f} Hz.{before}")
    else:
        rank = int((scores > scores[target]).sum()) + 1
        st.error(
            f"Wrong: it picked {FREQS[pick]:.1f} Hz. The true {FREQS[target]:.1f} Hz came in at number {rank} of 40."
            + before
        )
    if kind != "clean":
        added = (noisy - x)[OCC_IDX]
        level = realised_snr_db(x[OCC_IDX] - x[OCC_IDX].mean(1, keepdims=True), added - added.mean(1, keepdims=True))
        ratio = 10 ** (-level / 10)
        size = "as large as the EEG itself" if abs(ratio - 1) < 0.05 else f"{ratio:.1f} times as large as the EEG"
        st.caption(
            f"{snr_label(round(level, 1))} means that, over the nine decoding electrodes, the artifact is {size}. The "
            "ratio is one of amplitudes, not of powers."
        )

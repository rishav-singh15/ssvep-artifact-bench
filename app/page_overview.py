"""The one-minute version."""

from __future__ import annotations

import streamlit as st

from app.data_access import FIGURES, REPO_URL, load_json, load_summary, load_table, pct, pp
from ssvep_bench.labels import DENOISER_PLAIN, snr_label


def _tile(column, label: str, row, help_text: str) -> None:
    """A metric with its interval, from one row of summary_ci.csv."""
    if row is None or row.empty:
        column.metric(label, "not run")
        return
    r = row.iloc[0]
    column.metric(label, pct(r["accuracy_mean"], 1), help=help_text)
    column.caption(f"95% interval {pct(r['accuracy_lo'], 1)} to {pct(r['accuracy_hi'], 1)}")


def render() -> None:
    h, ci = load_json("headline.json"), load_table("summary_ci.csv")
    summary, source = load_summary()
    st.title("Where does denoising help a brain–computer interface?")
    st.write(
        "Look at a square that flickers 10 times a second and your visual cortex starts to follow it at 10 Hz. "
        "Put 40 squares on a screen, each with its own rhythm, and an EEG headset can read which one you are looking "
        "at. Until you blink, clench your jaw, or an electrode slips."
    )
    st.write(
        "This benchmark takes clean recordings from "
        f"{summary['subject'].nunique()} people, breaks them on purpose, and asks which repair actually brings the answer back."
    )
    if source in ("summary_smoke.csv", "sample_summary.csv"):
        st.warning("These numbers come from a small demonstration run, not from the full experiment.")

    if h:
        level = snr_label(h["snr_db"])
        lo, hi = h["fbcca_delta_ci"]
        unsure = " That could also be zero." if lo <= 0 <= hi else ""
        st.subheader("What came out")
        st.markdown(
            f"With **{h['window_s']:g} s** of EEG and mixed artifacts at **{level}**:\n\n"
            f"- A decoder **calibrated on the wearer** (eTRCA) goes from {pct(h['etrca_within_none_acc'], 1)} to "
            f"**{pct(h['etrca_within_best_acc'], 1)}** with the denoiser that suits it best, "
            f"{DENOISER_PLAIN[h['etrca_within_best_denoiser']]}: {pp(h['etrca_within_delta_pp'] / 100)}.\n"
            f"- A decoder that needs **no calibration** (FBCCA) goes from {pct(h['fbcca_none_acc'], 1)} to "
            f"**{pct(h['fbcca_best_acc'], 1)}** with the one that suits it best, "
            f"{DENOISER_PLAIN[h['fbcca_best_denoiser']]}: {pp(h['fbcca_delta_pp'] / 100)}.{unsure}"
        )
    image = FIGURES / "headline_delta_vs_snr.png"
    if image.is_file():
        st.image(str(image), width="stretch")
        st.caption("Above zero, the denoiser helped. Bands are 95% bootstrap intervals over people.")
    image = FIGURES / "ways_back.png"
    if image.is_file() and source == "summary_default.csv":
        st.subheader("Every remedy side by side")
        st.image(str(image), width="stretch")
        st.caption(
            "Two things to look for. Cleaning only the calibration recordings beats cleaning only the live signal. And a "
            "low-pass filter with a volume control gets most of the way to the network."
        )

    if ci is not None:

        def pick(decoder: str):
            return ci[
                (ci["decoder"] == decoder)
                & (ci["denoiser"] == "none")
                & (ci["artifact"] == "clean")
                & (ci["window_s"] == 1.0)
            ]

        a, b, c = st.columns(3)
        _tile(a, "FBCCA, clean, 1 s", pick("fbcca"), "No calibration, no artifacts, one second of EEG. Chance is 2.5%.")
        _tile(b, "Calibrated eTRCA, clean, 1 s", pick("etrca"), "Trained on 200 labelled trials of the same person.")
        if h:
            lo, hi = h["fbcca_delta_ci"]
            c.metric(
                "Best denoiser, FBCCA", pp(h["fbcca_delta_pp"] / 100), help="Change in accuracy at the condition above."
            )
            c.caption(f"95% interval {pp(lo / 100)} to {pp(hi / 100)}")

    left, right = st.columns(2)
    left.markdown(
        "**What this is**\n\n"
        "- Real EEG from a public dataset, with artifacts added at a known level\n"
        "- Every denoiser crossed with every decoder, on the same trials\n"
        "- Tested on people that no trained part had seen before"
    )
    right.markdown(
        "**What this is not**\n\n"
        "- Not dry-electrode data: the artifacts are added to wet-electrode recordings\n"
        "- Not an online test: people were told where to look and nobody got feedback\n"
        "- Not a claim about any product"
    )
    st.caption(f"Code, data sources and the longer story: {REPO_URL}")

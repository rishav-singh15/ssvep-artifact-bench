"""The tests, person by person."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.data_access import load_summary, load_table, pct, pp
from app.theme import style
from ssvep_bench.config import DECODERS, DENOISERS
from ssvep_bench.labels import ARTIFACT, BLUE, DECODER, DENOISER, MUTED, snr_label


def _pick(label: str, column, values, fmt, default=None, key=None):
    values = list(values)
    index = values.index(default) if default in values else 0
    return column.selectbox(label, values, index=index, format_func=fmt, key=key)


def render() -> None:
    st.title("Statistics")
    effect, gap = load_table("stats_denoise_effect.csv"), load_table("stats_calibration_gap.csv")
    if effect is None or gap is None:
        st.info("Run scripts/run_stats.py to fill this page.")
        return
    st.write(
        "Every comparison is paired: the same person, the same trials, the same artifacts, with and without the "
        "denoiser. The test is a Wilcoxon signed-rank test over people, corrected with Holm's method over all "
        "denoisers, windows and levels of one decoder."
    )

    st.subheader("Does denoising help this decoder?")
    a, b = st.columns(2)
    decoder = _pick("Decoder", a, [d for d in DECODERS if d in set(effect["decoder"])], DECODER.get, "etrca", "s-dec")
    artifact = _pick(
        "Artifact", b, [k for k in ARTIFACT if k in set(effect["artifact"])], ARTIFACT.get, "mixed", "s-art"
    )
    only = st.checkbox("Only rows with an adjusted p below 0.05")
    t = effect[(effect["decoder"] == decoder) & (effect["artifact"] == artifact)].copy()
    if only:
        t = t[t["p_holm"] < 0.05]
    t = t.sort_values("mean_diff", ascending=False)
    t["denoiser"] = t["denoiser"].map(DENOISER)
    t["level"] = t["snr_db"].map(snr_label)
    shown = t[["denoiser", "level", "window_s", "mean_none", "mean_denoised", "mean_diff", "ci_lo", "ci_hi", "p_holm", "rank_biserial"]]  # fmt: skip

    def highlight(row):
        colour = "background-color: rgba(37,125,224,0.14)" if row["p_holm"] < 0.05 else ""
        return [colour] * len(row)

    st.dataframe(
        shown.style.apply(highlight, axis=1).format(
            {"window_s": "{:g} s", "mean_none": pct, "mean_denoised": pct, "mean_diff": pp, "ci_lo": pp, "ci_hi": pp,
             "p_holm": "{:.2g}", "rank_biserial": lambda v: f"{v:+.2f}".replace("-", "−")}
        ),
        width="stretch", hide_index=True, height=360,
        column_config={"mean_none": "without", "mean_denoised": "with", "mean_diff": "change", "ci_lo": "95% from",
                       "ci_hi": "to", "p_holm": "p (Holm)", "rank_biserial": "effect size", "window_s": "window"},
    )  # fmt: skip
    st.caption(
        "Largest gain first. Shaded rows: adjusted p below 0.05. Effect size runs from −1 (everyone got worse) to +1 "
        "(everyone gained)."
    )

    st.subheader("Does denoising close the calibration gap?")
    st.write(
        "Calibration-free FBCCA with its best denoiser, against eTRCA calibrated on the wearer and left noisy. "
        "Negative means the calibrated decoder is still ahead."
    )
    g = gap.copy()
    g["condition"] = [
        "Clean" if a == "clean" else f"{ARTIFACT[a]}, {snr_label(v)}"
        for a, v in zip(g["artifact"], g["snr_db"], strict=True)
    ]
    g["fbcca_best_denoiser"] = g["fbcca_best_denoiser"].map(DENOISER)
    st.dataframe(
        g[["condition", "window_s", "fbcca_best_denoiser", "fbcca_best_acc", "etrca_none_acc", "gap_after",
           "gap_after_ci_lo", "gap_after_ci_hi", "p_holm"]].style.format(
            {"window_s": "{:g} s", "fbcca_best_acc": pct, "etrca_none_acc": pct, "gap_after": pp,
             "gap_after_ci_lo": pp, "gap_after_ci_hi": pp, "p_holm": "{:.2g}"}
        ),
        width="stretch", hide_index=True, height=300,
        column_config={"window_s": "window", "fbcca_best_denoiser": "best denoiser", "fbcca_best_acc": "FBCCA, denoised",
                       "etrca_none_acc": "eTRCA, calibrated", "gap_after": "difference", "gap_after_ci_lo": "95% from",
                       "gap_after_ci_hi": "to", "p_holm": "p (Holm)"},
    )  # fmt: skip

    st.subheader("Person by person")
    summary, _ = load_summary()
    a, b, c, d = st.columns(4)
    decoder = _pick("Decoder", a, [x for x in DECODERS if x in set(summary["decoder"])], DECODER.get, "etrca", "p-dec")
    here = summary[summary["decoder"] == decoder]
    artifact = _pick("Artifact", b, [k for k in ARTIFACT if k in set(here["artifact"])], ARTIFACT.get, "mixed", "p-art")
    here = here[here["artifact"] == artifact]
    snr = _pick("Level", c, sorted(here["snr_db"].unique(), reverse=True), snr_label, -5.0, "p-snr")
    T = _pick("Window", d, sorted(here["window_s"].unique()), lambda v: f"{v:g} s", 0.6, "p-win")
    wide = here[(here["snr_db"] == snr) & (here["window_s"] == T)].pivot(
        index="subject", columns="denoiser", values="accuracy"
    )
    candidates = [x for x in DENOISERS if x in wide.columns and x != "none"]
    if not candidates or "none" not in wide:
        st.info("Nothing to compare in this condition.")
        return
    best = max(candidates, key=lambda x: wide[x].mean())
    name = st.radio(
        "Compare no denoiser with", candidates, index=candidates.index(best), format_func=DENOISER.get, horizontal=True
    )
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 100], y=[0, 100], mode="lines", line=dict(color=MUTED, dash="dash", width=1.5), hoverinfo="skip"
    )
    fig.add_scatter(
        x=100 * wide["none"], y=100 * wide[name], mode="markers", text=[f"Subject {s}" for s in wide.index],
        marker=dict(color=BLUE, size=10, opacity=0.8, line=dict(color="white", width=1.5)),
        hovertemplate="%{text}: %{x:.0f}% → %{y:.0f}%<extra></extra>",
    )  # fmt: skip
    style(fig, 520, showlegend=False)
    after = DENOISER[name] if name.startswith("ica") else DENOISER[name][0].lower() + DENOISER[name][1:]
    fig.update_xaxes(title="Accuracy without denoising (%)", range=[0, 102])
    fig.update_yaxes(title=f"With {after} (%)", range=[0, 102])
    diff = wide[name] - wide["none"]
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.plotly_chart(fig, width="stretch", key="people")
    right.markdown(
        f"Each dot is one person. Above the dashed line, the denoiser helped.\n\n"
        f"It helped **{int((diff > 0).sum())}** of {len(diff)} people and hurt **{int((diff < 0).sum())}**. "
        f"The median change is **{pp(float(np.median(diff)))}**."
    )

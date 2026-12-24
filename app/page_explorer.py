"""Turn the knobs: which decoder, which denoiser, which artifact, how loud, how long."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.data_access import load_summary, load_table
from app.theme import BLUES, denoiser_legend, denoiser_line, ink_on_blue, style
from ssvep_bench.config import DECODERS, DENOISERS
from ssvep_bench.labels import ARTIFACT, DECODER, DENOISER, snr_label

METRICS = {"Accuracy": ("accuracy", "Accuracy (%)", 100.0), "ITR": ("itr_bpm", "ITR (bits/min)", 1.0)}


def _known(values, order) -> list[str]:
    present = set(values)
    return [v for v in order if v in present]


def render() -> None:
    st.title("Explorer")
    st.write(
        "Each point is a mean over subjects; bars are 95% bootstrap intervals over the same subjects. "
        "Nothing is pooled across people before averaging."
    )
    summary, source = load_summary()
    ci = load_table("summary_ci.csv")
    if ci is None:
        from ssvep_bench.stats import ci_table

        ci = ci_table(summary, ["decoder", "denoiser", "artifact", "snr_db", "window_s", "protocol"])

    left, mid, right = st.columns([2, 2, 1])
    decoders = left.multiselect(
        "Decoders",
        _known(ci["decoder"], DECODERS),
        default=[d for d in ("fbcca", "etrca") if d in set(ci["decoder"])],
        format_func=DECODER.get,
    )
    denoisers = mid.multiselect(
        "Denoisers",
        _known(ci["denoiser"], DENOISERS),
        default=[d for d in ("none", "regression", "ld_edn", "ld_indomain") if d in set(ci["denoiser"])],
        format_func=DENOISER.get,
    )
    metric, y_title, scale = METRICS[right.radio("Metric", list(METRICS), horizontal=True)]

    left, mid = st.columns([2, 3])
    artifact = left.selectbox(
        "Artifact", [a for a in ("mixed", "clean", "emg", "pop", "eog", "drift") if a in set(ci["artifact"])],
        format_func=ARTIFACT.get,
    )  # fmt: skip
    here = ci[ci["artifact"] == artifact]
    levels = sorted(here["snr_db"].unique(), reverse=True)
    if len(levels) > 1:
        snr = mid.select_slider(
            "Artifact level (SNR; further right is worse)",
            levels,
            value=levels[len(levels) // 2],
            format_func=snr_label,
        )
    else:
        snr = levels[0]
        mid.caption(f"This condition was run at one level: {snr_label(snr)}.")

    if not decoders or not denoisers:
        st.info("Pick at least one decoder and one denoiser.")
        return

    here = here[here["snr_db"] == snr]
    st.html(denoiser_legend([d for d in DENOISERS if d in denoisers]))
    columns = st.columns(len(decoders))
    top = scale * here[here["decoder"].isin(decoders) & here["denoiser"].isin(denoisers)][f"{metric}_hi"].max()
    for col, decoder in zip(columns, decoders, strict=True):
        fig = go.Figure()
        for name in denoisers:
            d = here[(here["decoder"] == decoder) & (here["denoiser"] == name)].sort_values("window_s")
            if d.empty:
                continue
            mean = scale * d[f"{metric}_mean"]
            fig.add_scatter(
                x=d["window_s"], y=mean, name=DENOISER[name], mode="lines+markers",
                error_y=dict(array=scale * d[f"{metric}_hi"] - mean, arrayminus=mean - scale * d[f"{metric}_lo"],
                             thickness=1.2, width=0),
                hovertemplate="%{y:.1f}<extra>" + DENOISER[name] + "</extra>", **denoiser_line(name),
            )  # fmt: skip
        style(fig, 380, hovermode="x unified", showlegend=False)
        fig.update_xaxes(title="Decision window (s)", tickvals=sorted(here["window_s"].unique()))
        fig.update_yaxes(title=y_title if decoder == decoders[0] else None, range=[0, 1.05 * max(top, 1e-9)])
        col.markdown(f"**{DECODER[decoder]}**")
        col.plotly_chart(fig, width="stretch", key=f"lines-{decoder}")
        if not len(fig.data):
            col.caption("Not run in this condition.")

    st.subheader("One pipeline, every condition")
    left, right = st.columns(2)
    decoder = left.selectbox("Decoder", _known(ci["decoder"], DECODERS), index=1 if len(ci["decoder"].unique()) > 1 else 0, format_func=DECODER.get)  # fmt: skip
    denoiser = right.selectbox("Denoiser", _known(ci["denoiser"], DENOISERS), format_func=DENOISER.get)
    grid = ci[(ci["decoder"] == decoder) & (ci["denoiser"] == denoiser) & ci["artifact"].isin(["clean", "mixed"])]
    table = grid.pivot_table(index="window_s", columns="snr_db", values=f"{metric}_mean", dropna=False)
    table = scale * table[sorted(table.columns, reverse=True)]
    heat = go.Figure(
        go.Heatmap(
            z=table.to_numpy(), x=[snr_label(s) for s in table.columns], y=[f"{T:g} s" for T in table.index],
            colorscale=BLUES, zmin=0, hovertemplate="%{y}, %{x}: %{z:.1f}<extra></extra>",
            colorbar=dict(title=y_title, thickness=12), xgap=2, ygap=2,
        )
    )  # fmt: skip
    largest = max(float(np.nanmax(table.to_numpy())), 1e-9)
    for T, row in table.iterrows():
        for level, value in row.dropna().items():
            heat.add_annotation(
                x=snr_label(level), y=f"{T:g} s", text=f"{value:.0f}", showarrow=False,
                font=dict(size=15, color=ink_on_blue(value / largest)),
            )  # fmt: skip
    style(heat, 340)
    heat.update_xaxes(title="Mixed artifacts at", showline=False, ticks="")
    heat.update_yaxes(title="Decision window", showgrid=False)
    st.plotly_chart(heat, width="stretch", key="heat")

    with st.expander("The numbers behind these charts"):
        st.dataframe(ci[ci["artifact"] == artifact], width="stretch", hide_index=True)
    st.caption(f"Source: results/{source} and results/summary_ci.csv.")

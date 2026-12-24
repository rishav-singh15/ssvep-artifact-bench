"""Figures for the README and the notes. Every one is drawn from files in results/, or from the recordings."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .labels import (  # noqa: E402
    ARTIFACT,
    BLUE,
    DECODER,
    GRID,
    INK,
    MUTED,
    ORANGE,
    denoiser_label,
    denoiser_style,
    in_order,
    snr_label,
)
from .stats import bootstrap_ci, paired_differences  # noqa: E402

DPI = 150
BLUES = LinearSegmentedColormap.from_list("bench_blues", ["#F2F7FE", "#84B9F3", "#257DE0", "#0E3D7E"])


def apply_style() -> None:
    """Left and bottom axes only, three text sizes, legends without boxes."""
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 11,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.titlelocation": "left",
            "axes.titleweight": "regular",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.constrained_layout.use": True,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def _line_kwargs(name: str) -> dict:
    s = denoiser_style(name)
    return {
        "color": s["color"],
        "linestyle": s["dash"],
        "marker": s["marker"],
        "markerfacecolor": s["color"] if s["filled"] else "white",
        "markeredgecolor": s["color"],
        "markeredgewidth": 1.6,
        "markersize": 6.5,
        "linewidth": 2.0,
    }


def _legend(fig: plt.Figure, names: list[str], ncols: int | None = None) -> None:
    handles = [Line2D([], [], label=denoiser_label(n), **_line_kwargs(n)) for n in names]
    fig.legend(
        handles=handles, loc="outside upper left", ncols=ncols or len(names), handlelength=2.6, columnspacing=1.6
    )


def _n(summary: pd.DataFrame) -> int:
    return int(summary["subject"].nunique())


# --------------------------------------------------------------------------------------------------
# 1. The headline
# --------------------------------------------------------------------------------------------------
def plot_headline(
    summary: pd.DataFrame,
    path: Path = Path("figures/headline_delta_vs_snr.png"),
    window_s: float = 0.6,
    floor_pp: float = -32.0,
) -> tuple[plt.Figure, Path]:
    """Change in accuracy (denoised minus not) against artifact level, one panel per decoder."""
    apply_style()
    data = summary[(summary["artifact"] == "mixed") & (summary["window_s"] == window_s)]
    decoders = [d for d in ("fbcca", "xs_etrca", "etrca") if d in set(data["decoder"])]
    denoisers = [d for d in in_order(data["denoiser"]) if d != "none"]
    levels = sorted(data["snr_db"].unique(), reverse=True)
    pos = {s: i for i, s in enumerate(levels)}
    titles = {
        "fbcca": "FBCCA\nnothing calibrated",
        "xs_etrca": "eTRCA, borrowed templates\nnothing calibrated on the wearer",
        "etrca": "eTRCA\ncalibrated on the wearer",
    }

    fig, axes = plt.subplots(1, len(decoders), figsize=(9.6, 4.3), sharey=True, squeeze=False)
    drawn: set[str] = set()
    for ax, decoder in zip(axes[0], decoders, strict=True):
        ax.axhline(0, color=MUTED, lw=1.2)
        off_scale: list[tuple[str, float, float]] = []
        for name in denoisers:
            d = paired_differences(
                data,
                "accuracy",
                {"decoder": decoder, "denoiser": name},
                {"decoder": decoder, "denoiser": "none"},
                ["snr_db"],
            )
            ci = {s: bootstrap_ci(100 * g["diff"].to_numpy()) for s, g in d.groupby("snr_db")}
            mean, lo, hi = (np.array([ci[s][k] for s in levels]) for k in range(3))
            if mean.min() < floor_pp:
                off_scale.append((name, mean.min(), mean.max()))
                continue
            x = np.array([pos[s] for s in levels])
            ax.fill_between(x, lo, hi, color=denoiser_style(name)["color"], alpha=0.13, lw=0)
            ax.plot(x, mean, **_line_kwargs(name))
            drawn.add(name)
        for name, low, high in off_scale:
            ax.text(
                0.02, 0.02, f"{denoiser_label(name)}: off the scale,\n{low:.0f} to {high:.0f} points".replace("-", "−"),
                transform=ax.transAxes, fontsize=9.5, color=MUTED, va="bottom",
            )  # fmt: skip
        ax.set_title(titles[decoder], fontsize=11)
        ax.set_xticks(range(len(levels)), [snr_label(s).removesuffix(" dB") for s in levels])
        ax.margins(x=0.08)
        ax.grid(axis="y")
    axes[0][0].set_ylabel("Change in accuracy\n(percentage points)")
    axes[0][len(decoders) // 2].set_xlabel("Level of the mixed artifact, SNR in dB (further right is worse)")
    _legend(fig, [d for d in denoisers if d in drawn])
    return fig, _save(fig, path)


# --------------------------------------------------------------------------------------------------
# 2. Accuracy against window length
# --------------------------------------------------------------------------------------------------
def plot_acc_vs_window(
    summary: pd.DataFrame,
    conditions: list[tuple[str, float]],
    path: Path = Path("figures/acc_vs_window.png"),
    leave_out: tuple[str, ...] = ("ica",),
) -> tuple[plt.Figure, Path]:
    """Mean accuracy per window: one row per condition, one column per decoder, one line per denoiser."""
    apply_style()
    decoders = [d for d in ("fbcca", "xs_etrca", "etrca") if d in set(summary["decoder"])]
    names = [d for d in in_order(summary["denoiser"]) if d not in leave_out]
    fig, axes = plt.subplots(
        len(conditions), len(decoders), figsize=(9.6, 3.1 * len(conditions)), sharex=True, sharey=True, squeeze=False
    )
    for row, (artifact, snr) in zip(axes, conditions, strict=True):
        cond = summary[(summary["artifact"] == artifact) & (summary["snr_db"] == snr)]
        for ax, decoder in zip(row, decoders, strict=True):
            for name in names:
                d = cond[(cond["decoder"] == decoder) & (cond["denoiser"] == name)]
                if d.empty:
                    continue
                stats = d.groupby("window_s")["accuracy"].apply(lambda v: bootstrap_ci(100 * v.to_numpy()))
                x = stats.index.to_numpy()
                mean, lo, hi = np.array(stats.tolist()).T
                ax.fill_between(x, lo, hi, color=denoiser_style(name)["color"], alpha=0.10, lw=0)
                ax.plot(x, mean, **_line_kwargs(name))
            ax.grid(axis="y")
            ax.set_ylim(0, 102)
            ax.set_xticks(sorted(cond["window_s"].unique()))
            label = "Clean recordings" if artifact == "clean" else f"{ARTIFACT[artifact]} artifacts at {snr_label(snr)}"
            ax.set_title(f"{label}\n{DECODER[decoder]}" if ax is row[0] else f"\n{DECODER[decoder]}")
        row[0].set_ylabel("Accuracy (%)")
    axes[-1][len(decoders) // 2].set_xlabel("Decision window (s)")
    _legend(fig, names)
    return fig, _save(fig, path)


# --------------------------------------------------------------------------------------------------
# 3. ITR
# --------------------------------------------------------------------------------------------------
def plot_itr_heatmaps(
    summary: pd.DataFrame, pipelines: list[tuple[str, str]], path: Path = Path("figures/itr_heatmaps.png")
) -> tuple[plt.Figure, Path]:
    """Mean ITR over window x level, one heatmap per (decoder, denoiser)."""
    apply_style()
    data = summary[summary["artifact"].isin(["clean", "mixed"])]
    tables = []
    for decoder, denoiser in pipelines:
        d = data[(data["decoder"] == decoder) & (data["denoiser"] == denoiser)]
        t = d.pivot_table(index="window_s", columns="snr_db", values="itr_bpm")
        tables.append(t[sorted(t.columns, reverse=True)])
    top = max(t.to_numpy().max() for t in tables)
    fig, axes = plt.subplots(1, len(pipelines), figsize=(9.6, 3.5), sharey=True, squeeze=False)
    for ax, (decoder, denoiser), t in zip(axes[0], pipelines, tables, strict=True):
        z = t.to_numpy()
        im = ax.imshow(z, cmap=BLUES, vmin=0, vmax=top, aspect="auto", origin="lower")
        for i, j in np.ndindex(z.shape):
            ax.text(
                j,
                i,
                f"{z[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if z[i, j] > 0.45 * top else INK,
            )
        ax.set_xticks(range(z.shape[1]), [snr_label(s).removesuffix(" dB").replace("clean", "none") for s in t.columns])
        ax.set_yticks(range(z.shape[0]), [f"{T:g}" for T in t.index])
        ax.set_title(f"{DECODER[decoder]}\n{denoiser_label(denoiser).lower().replace('ica', 'ICA')}")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("Decision window (s)")
    fig.supxlabel("Level of the mixed artifact (SNR in dB)", fontsize=11)
    fig.colorbar(im, ax=axes[0].tolist(), label="ITR (bits/min)", shrink=0.9, pad=0.02)
    return fig, _save(fig, path)


# --------------------------------------------------------------------------------------------------
# 4. One artifact at a time
# --------------------------------------------------------------------------------------------------
def plot_artifact_type_ablation(
    summary: pd.DataFrame,
    path: Path = Path("figures/artifact_type_ablation.png"),
    window_s: float = 1.0,
    snr_db: float = 0.0,
    leave_out: tuple[str, ...] = ("ica",),
) -> tuple[plt.Figure, Path]:
    """Bars: accuracy with the artifact and no denoiser. Markers: the same after each denoiser."""
    apply_style()
    data = summary[(summary["window_s"] == window_s)]
    kinds = [k for k in ("drift", "eog", "pop", "emg") if k in set(data["artifact"])]
    names = [d for d in in_order(data["denoiser"]) if d not in leave_out and d != "none"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, decoder in zip(axes, ("fbcca", "etrca"), strict=True):
        clean = data[(data["artifact"] == "clean") & (data["decoder"] == decoder) & (data["denoiser"] == "none")]
        level = 100 * clean["accuracy"].mean()
        ax.axhline(level, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax.text(
            len(kinds) - 0.45, level + 1.2, f"clean, {level:.0f}%", ha="right", va="bottom", fontsize=10, color=MUTED
        )
        for i, kind in enumerate(kinds):
            cell = data[(data["artifact"] == kind) & (data["snr_db"] == snr_db) & (data["decoder"] == decoder)]

            def interval(name: str, cell: pd.DataFrame = cell) -> tuple[float, float, float]:
                return bootstrap_ci(100 * cell.loc[cell["denoiser"] == name, "accuracy"].to_numpy())

            mean, lo, hi = interval("none")
            ax.bar(i, mean, width=0.72, color="#DADADA", lw=0)
            ax.plot([i - 0.32] * 2, [lo, hi], color=MUTED, lw=1.4)
            for name, dx in zip(names, np.linspace(-0.18, 0.28, len(names)), strict=True):
                m, a, b = interval(name)
                ax.plot([i + dx] * 2, [a, b], color=denoiser_style(name)["color"], lw=1.6)
                ax.plot(i + dx, m, **(_line_kwargs(name) | {"linestyle": "none"}))
        ax.set_xticks(range(len(kinds)), [ARTIFACT[k] for k in kinds])
        ax.tick_params(axis="x", length=0, labelsize=10.5)
        ax.set_ylim(0, 108)
        ax.set_title(DECODER[decoder] + (", nothing calibrated" if decoder == "fbcca" else " on the wearer"))
        ax.grid(axis="y")
    axes[0].set_ylabel("Accuracy (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#DADADA", label=denoiser_label("none"))]
    handles += [Line2D([], [], label=denoiser_label(n), **(_line_kwargs(n) | {"linestyle": "none"})) for n in names]
    fig.legend(handles=handles, loc="outside upper left", ncols=len(handles), columnspacing=1.6, handletextpad=0.5)
    return fig, _save(fig, path)


# --------------------------------------------------------------------------------------------------
# 5. Does the code agree with the literature on clean data?
# --------------------------------------------------------------------------------------------------
def plot_sanity_clean(
    summary: pd.DataFrame,
    path: Path = Path("figures/sanity_clean.png"),
    published: list[tuple[str, float, float]] | None = None,
) -> tuple[plt.Figure, Path]:
    """Clean accuracy of every decoder against window length. `published`: (decoder, window, accuracy)."""
    apply_style()
    data = summary[(summary["artifact"] == "clean") & (summary["denoiser"] == "none")]
    look = {
        "etrca": (ORANGE, "-", "s"), "trca": (ORANGE, (0, (2, 1.5)), "s"),
        "fbcca": (BLUE, "-", "o"), "cca": (BLUE, (0, (2, 1.5)), "o"),
        "xs_etrca": ("#6A4CE2", "-", "^"), "cnn": ("#6A4CE2", (0, (2, 1.5)), "^"),
    }  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ends = []
    for decoder, (color, dash, marker) in look.items():
        d = data[data["decoder"] == decoder]
        if d.empty:
            continue
        stats = d.groupby("window_s")["accuracy"].apply(lambda v: bootstrap_ci(100 * v.to_numpy()))
        x = stats.index.to_numpy()
        mean, lo, hi = np.array(stats.tolist()).T
        ax.fill_between(x, lo, hi, color=color, alpha=0.10, lw=0)
        ax.plot(
            x,
            mean,
            color=color,
            ls=dash,
            marker=marker,
            lw=2,
            ms=6.5,
            mew=1.6,
            mec=color,
            mfc=color if dash == "-" else "white",
        )
        ends.append([mean[-1], DECODER[decoder]])
    ends.sort()
    placed: list[float] = []
    for true, _ in ends:  # names at the line ends, nudged apart where lines meet
        placed.append(max(true, placed[-1] + 5.6) if placed else true)
    over = max(0.0, placed[-1] - 98) if placed else 0.0
    for i, (true, label) in enumerate(ends):
        y = placed[i] - (over if placed[i] > 80 else 0)
        ax.plot([1.012, 1.045], [true, y], color=MUTED, lw=0.8, clip_on=False)
        ax.text(1.052, y, label, va="center", fontsize=10.5)
    for _, T, acc in published or []:
        ax.plot(T, 100 * acc, marker="X", ms=10, color=INK, mec="white", mew=1.2, ls="none", zorder=5)
    if published:
        ax.plot([], [], marker="X", ms=9, color=INK, mec="white", ls="none", label="published for calibrated eTRCA")
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.12), handletextpad=0.4)
    ax.set_xlim(0.17, 1.02)
    ax.set_ylim(0, 102)
    ax.set_xticks(sorted(data["window_s"].unique()))
    ax.set_xlabel("Decision window (s)")
    ax.set_ylabel("Accuracy on clean trials (%)")
    ax.grid(axis="y")
    return fig, _save(fig, path)


# --------------------------------------------------------------------------------------------------
# 6. What actually helps
# --------------------------------------------------------------------------------------------------
def plot_ways_back(
    where: pd.DataFrame,
    simple: pd.DataFrame,
    borrowed: pd.DataFrame,
    summary: pd.DataFrame,
    path: Path = Path("figures/ways_back.png"),
    window_s: float = 0.6,
    snr_db: float = -5.0,
) -> tuple[plt.Figure, Path]:
    """Accuracy of every remedy in one condition, from the side studies: dots with 95% intervals."""
    apply_style()
    violet = "#6A4CE2"
    w = where[(where["window_s"] == window_s) & (where["artifact"] == "mixed") & (where["snr_db"] == snr_db)]
    w = w.set_index(["calibration", "live"])["accuracy"]
    f = simple[(simple["window_s"] == window_s) & (simple["decoder"] == "etrca")]
    f = f.set_index(["fix", "unit_rms"])["accuracy"]
    b = borrowed[(borrowed["window_s"] == window_s) & (borrowed["denoiser"] == "ld_edn")].set_index("trained_on")[
        "accuracy"
    ]
    m = summary[(summary["artifact"] == "mixed") & (summary["snr_db"] == snr_db) & (summary["window_s"] == window_s)]
    fbcca = m[m["decoder"] == "fbcca"]
    best = fbcca.groupby("denoiser")["accuracy"].mean().drop("none").idxmax()
    plain = fbcca[fbcca["denoiser"] == "none"]["accuracy"]
    groups = [
        ("Nothing from the wearer", [
            ("FBCCA, no remedy", plain, MUTED),
            ("FBCCA with its best denoiser", fbcca[fbcca["denoiser"] == best]["accuracy"], BLUE),
            ("Borrowed templates, live signal denoised", b["clean"], BLUE),
            ("The same, taught on noisy denoised recordings", b["same noise and denoiser"], BLUE),
        ]),
        ("Calibrated on the wearer", [
            ("eTRCA, no remedy", f["none", False], MUTED),
        ]),
        ("... plus two lines of code", [
            ("Every trial scaled to the same loudness", f["none", True], violet),
            ("Low-pass filter at 30 Hz", f["lowpass_30", False], violet),
            ("Both", f["lowpass_30", True], violet),
        ]),
        ("... plus a learned denoiser", [
            ("On the live signal only", w["noisy", "ld_edn"], BLUE),
            ("On the calibration recordings only", w["ld_edn", "noisy"], BLUE),
            ("On both", w["ld_edn", "ld_edn"], BLUE),
        ]),
        ("... plus a calibration without artifacts", [
            ("No denoiser", w["clean", "noisy"], INK),
            ("Live signal denoised", w["clean", "ld_edn"], INK),
        ]),
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    y, ticks, labels = 0.0, [], []
    for title, rows in groups:
        ax.text(
            -0.015, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11, weight="bold"
        )
        y += 1
        for label, values, color in rows:
            mean, lo, hi = bootstrap_ci(100 * values.to_numpy())
            ax.plot([lo, hi], [y, y], color=color, lw=2.2, solid_capstyle="butt")
            ax.plot(mean, y, "o", ms=8, color=color, mec="white", mew=1.2)
            ax.text(hi + 0.8, y, f"{mean:.1f}", va="center", fontsize=10)
            if label == "eTRCA, no remedy":
                start = (mean, y)
            ticks.append(y)
            labels.append(label)
            y += 1
        y += 0.45
    ax.plot([start[0]] * 2, [start[1] + 0.35, y - 1.2], color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.set_yticks(ticks, labels, fontsize=10.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.9, -0.7)
    ax.set_xlim(0, 45)
    ax.set_xlabel(f"Accuracy (%), {window_s:g} s window, mixed artifacts at {snr_label(snr_db)}")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    return fig, _save(fig, path)


# --------------------------------------------------------------------------------------------------
# 7. What the artifacts look like, before and after the filter every decoder uses
# --------------------------------------------------------------------------------------------------
def plot_artifact_gallery(
    trial: np.ndarray,
    noisy: dict[str, np.ndarray],
    filtered: dict[str, np.ndarray],
    path: Path = Path("figures/artifact_gallery.png"),
    pad: int = 50,
    fs: int = 250,
) -> tuple[plt.Figure, Path]:
    """One real trial at one electrode with each artifact on it: raw on the left, 6-90 Hz on the right.

    `trial`: (350,) as recorded; `noisy[kind]`: (350,) with the artifact; `filtered[kind]`: (350,) after
    sub-band 1, with `filtered["clean"]` for comparison.
    """
    apply_style()
    kinds = [k for k in ("drift", "eog", "pop", "emg") if k in noisy]
    t = (np.arange(len(trial)) - pad) / fs
    fig, axes = plt.subplots(
        len(kinds), 2, figsize=(9.6, 1.45 * len(kinds) + 0.6), sharex=True, sharey="row", squeeze=False
    )
    for (left, right), kind in zip(axes, kinds, strict=True):
        left.plot(t, noisy[kind] - noisy[kind].mean(), color=ORANGE, lw=1.4)
        left.plot(t, trial - trial.mean(), color=INK, lw=1.2)
        right.plot(t, filtered[kind], color=ORANGE, lw=1.4)
        right.plot(t, filtered["clean"], color=INK, lw=1.2)
        left.set_ylabel(ARTIFACT[kind], rotation=0, ha="right", va="center", labelpad=8)
        for ax in (left, right):
            ax.axvspan(0, 1, color=MUTED, alpha=0.07, lw=0)
    axes[0][0].set_title("At the electrode (µV)")
    axes[0][1].set_title("What the decoder gets, 6 to 90 Hz (µV)")
    for ax in axes[-1]:
        ax.set_xlabel("Time into the decision window (s)")
    handles = [
        Line2D([], [], color=INK, lw=1.6, label="as recorded"),
        Line2D([], [], color=ORANGE, lw=1.6, label="with the artifact"),
    ]
    fig.legend(handles=handles, loc="outside upper left", ncols=2)
    return fig, _save(fig, path)

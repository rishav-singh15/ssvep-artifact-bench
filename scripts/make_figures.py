"""Figures, headline numbers, and the generated parts of the README.

    python scripts/make_figures.py --headline           # results/headline.json only
    python scripts/make_figures.py --all --readme       # everything

The README's prose is written by hand, but its numbers are not. Each generated block sits between two HTML
comments and is rewritten from results/. For the numbers in running text there is results/readme_facts.json: it
lists each one with the file it came from, and a test fails if the README quotes a result that is not on the list.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssvep_bench.config import CLEAN_SNR  # noqa: E402
from ssvep_bench.labels import DECODER, DENOISER, DENOISER_PLAIN, snr_label  # noqa: E402
from ssvep_bench.stats import bootstrap_ci, paired_differences  # noqa: E402

log = logging.getLogger("make_figures")
HEAD_T, HEAD_SNR = 0.6, -5.0
USABLE = 0.70  # the accuracy below which people generally find a speller too frustrating to use


def minus(text: str) -> str:
    """Hyphen-minus to a real minus sign, in front of digits only."""
    return re.sub(r"(?<![\w])-(?=\d)", "−", text)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def pp(x: float, digits: int = 1) -> str:
    return minus(f"{100 * x:+.{digits}f}")


def p_text(p: float | None) -> str:
    if p is None or np.isnan(p):
        return "too few people for a test"
    return "Holm-adjusted p < 0.001" if p < 0.001 else f"Holm-adjusted p = {p:.2g}"


def finite(value):
    """NaN is not valid JSON; write null instead."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    return None if isinstance(value, float) and np.isnan(value) else value


# --------------------------------------------------------------------------------------------------
# Headline
# --------------------------------------------------------------------------------------------------
def _best(summary: pd.DataFrame, effect: pd.DataFrame, decoder: str, T: float, snr: float) -> dict:
    """The denoiser with the highest mean accuracy in one condition, its gain and its test."""
    cell = summary[(summary["artifact"] == "mixed") & (summary["window_s"] == T) & (summary["snr_db"] == snr)]
    wide = cell[cell["decoder"] == decoder].pivot(index="subject", columns="denoiser", values="accuracy")
    names = [c for c in wide.columns if c != "none"]
    best = wide[names].mean().idxmax()
    diff = wide[best] - wide["none"]
    mean, lo, hi = bootstrap_ci(diff.to_numpy())
    row = effect[
        (effect["decoder"] == decoder) & (effect["denoiser"] == best) & (effect["artifact"] == "mixed")
        & (effect["window_s"] == T) & (effect["snr_db"] == snr)
    ].iloc[0]  # fmt: skip
    return {
        "none": float(wide["none"].mean()),
        "best": best,
        "best_acc": float(wide[best].mean()),
        "delta": mean,
        "ci": [lo, hi],
        "p_holm": float(row["p_holm"]),
        "improved": int((diff > 0).sum()),
        "n": len(diff),
    }


def headline(summary: pd.DataFrame, effect: pd.DataFrame, name: str, run: dict) -> dict:
    """The few numbers everything else hangs on, for one window and one artifact level."""
    windows, levels = set(summary["window_s"]), set(summary.loc[summary["artifact"] == "mixed", "snr_db"])
    T = HEAD_T if HEAD_T in windows else max(windows)
    snr = HEAD_SNR if HEAD_SNR in levels else min(levels)
    out: dict = {"run": name, "window_s": T, "snr_db": snr, "artifact": "mixed"}
    clean = summary[(summary["artifact"] == "clean") & (summary["denoiser"] == "none")]
    for decoder, key in (("fbcca", "fbcca"), ("etrca", "etrca_within"), ("xs_etrca", "xs_etrca")):
        if decoder not in set(summary["decoder"]):
            continue
        b = _best(summary, effect, decoder, T, snr)
        out |= {
            f"{key}_clean_acc": float(
                clean[(clean["decoder"] == decoder) & (clean["window_s"] == T)]["accuracy"].mean()
            ),
            f"{key}_none_acc": b["none"],
            f"{key}_best_denoiser": b["best"],
            f"{key}_best_acc": b["best_acc"],
            f"{key}_delta_pp": 100 * b["delta"],
            f"{key}_delta_ci": [100 * c for c in b["ci"]],
            f"{key}_p_holm": b["p_holm"],
            f"{key}_n_improved": b["improved"],
        }
    # At which level does the denoised calibration-free decoder stop being usable, given a full second?
    T_long = max(windows)
    mixed = summary[(summary["window_s"] == T_long) & (summary["decoder"] == "fbcca") & (summary["denoiser"] != "none")]
    per_level = (
        mixed.groupby(["snr_db", "denoiser"])["accuracy"].mean().groupby("snr_db").max().sort_index(ascending=False)
    )
    below = [s for s, a in per_level.items() if a < USABLE]
    out |= {
        "usable_threshold": USABLE,
        "usable_window_s": T_long,
        "snr_where_fbcca_best_below_70pct": None if not below else ("clean" if below[0] == CLEAN_SNR else below[0]),
        "fbcca_best_acc_by_level_at_long_window": {snr_label(s): float(a) for s, a in per_level.items()},
        "n_subjects": int(summary["subject"].nunique()),
        "artifact_source": run.get("artifact_source"),
        "source_fingerprint": run.get("source_fingerprint"),
        "git_commit": run.get("git_commit"),
    }
    return out


def headline_sentence(h: dict) -> str:
    """The README's opening result, written from headline.json. The verbs follow the confidence intervals."""

    def result(key: str) -> str:
        lo, hi = h[f"{key}_delta_ci"]
        before, after = pct(h[f"{key}_none_acc"]), pct(h[f"{key}_best_acc"])
        if lo > 0 or hi < 0:
            change = f"it {'lifts' if lo > 0 else 'lowers'} accuracy from {before} to {after}"
        else:
            change = f"it does not clearly change accuracy: {before} to {after}"
        best = h[f"{key}_best_denoiser"]
        return (
            f"is {DENOISER_PLAIN.get(best, best)}, and {change} ({pp(h[f'{key}_delta_pp'] / 100)} points, "
            f"95% CI {pp(lo / 100)} to {pp(hi / 100)}, {p_text(h[f'{key}_p_holm'])})"
        )

    return (
        f"**Headline.** With {h['window_s']:g} s of EEG and mixed artifacts at {snr_label(h['snr_db'])}, the best denoiser "
        f"for a decoder *calibrated on the wearer* (eTRCA) {result('etrca_within')}. For a *calibration-free* decoder "
        f"(FBCCA), the best one {result('fbcca')}. n = {h['n_subjects']} people. Chance is 2.5%."
    )


# --------------------------------------------------------------------------------------------------
# README blocks and facts
# --------------------------------------------------------------------------------------------------
def replace_block(text: str, name: str, body: str) -> str:
    start, end = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
    if start not in text or end not in text:
        raise ValueError(f"README has no {name} block")
    before, rest = text.split(start, 1)
    return before + start + "\n" + body.strip() + "\n" + end + rest.split(end, 1)[1]


def key_table(summary: pd.DataFrame, h: dict) -> str:
    """Accuracy without and with the learned denoiser, for the decoders and levels that matter."""
    T = h["window_s"]
    data = summary[(summary["window_s"] == T) & summary["artifact"].isin(["clean", "mixed"])]
    levels = [s for s in (CLEAN_SNR, 5.0, 0.0, -5.0, -10.0) if s in set(data["snr_db"])]
    names = [d for d in DENOISER if d in set(data["denoiser"])]
    rows = [
        "| Decoder | Denoiser | " + " | ".join(snr_label(s) for s in levels) + " |",
        "|---|---|" + "---:|" * len(levels),
    ]
    for decoder in ("fbcca", "xs_etrca", "etrca"):
        cell = data[data["decoder"] == decoder]
        means = cell.groupby(["denoiser", "snr_db"])["accuracy"].mean()
        for i, name in enumerate(names):
            values = [100 * means[name, s] for s in levels]
            best = [100 * max(means[n, s] for n in names) for s in levels]
            shown = [
                f"**{v:.1f}**" if round(v, 1) == round(b, 1) else f"{v:.1f}" for v, b in zip(values, best, strict=True)
            ]
            rows.append(f"| {DECODER[decoder] if i == 0 else ''} | {DENOISER[name]} | " + " | ".join(shown) + " |")
    return "\n".join(rows)


def latency_table(results: Path) -> str:
    t = pd.read_csv(results / "latency.csv")
    order = {"denoise": 0, "filter": 1, "decode": 2}  # as they happen
    t = t.sort_values("step", key=lambda c: c.map(lambda step: order.get(re.split(r"[ :]", step)[0], 9)), kind="stable")
    rows = ["| Step | Median, ms |", "|---|---:|"]
    return "\n".join(rows + [f"| {r.step[0].upper() + r.step[1:]} | {r.median_ms:.2f} |" for r in t.itertuples()])


def build_facts(summary: pd.DataFrame, h: dict, results: Path) -> dict[str, dict]:
    """Every result that a text in this repo may quote: {name: {value, texts, source}}.

    `texts` are the ways it may be written. A paragraph that quotes results ends with an invisible comment naming
    the facts it used, and scripts/check_numbers.py compares the two.
    """
    facts: dict[str, dict] = {}

    def add(name: str, value: float, source: str, *texts: str) -> None:
        facts[name] = {"value": float(value), "texts": [minus(t) for t in texts], "source": source}

    def share(name: str, v: float, source: str) -> None:
        add(name, v, source, pct(v), pct(v, 0), f"{100 * v:.1f}", f"{100 * v:.0f}")

    def change(name: str, v: float, source: str) -> None:
        add(name, v, source, pp(v), pp(v, 0), f"{abs(100 * v):.1f}", f"{abs(100 * v):.0f}")

    def gain(name: str, diff: pd.Series, source: str) -> None:
        """A paired difference with its interval: `name`, `name/lo` and `name/hi`."""
        for suffix, v in zip(("", "/lo", "/hi"), bootstrap_ci(diff.dropna().to_numpy()), strict=True):
            change(name + suffix, v, source)

    src = f"summary_{h['run']}.csv"
    keys = ["decoder", "denoiser", "artifact", "snr_db", "window_s"]

    def tag(parts) -> str:
        return "/".join(f"{x:g}" if isinstance(x, float) else str(x) for x in parts)

    for key, g in summary.groupby(keys):
        share("acc/" + tag(key), g["accuracy"].mean(), src)
        add("itr/" + tag(key), g["itr_bpm"].mean(), src, f"{g['itr_bpm'].mean():.0f}")
    for decoder in summary["decoder"].unique():
        for name in [d for d in summary["denoiser"].unique() if d != "none"]:
            d = paired_differences(
                summary,
                "accuracy",
                {"decoder": decoder, "denoiser": name},
                {"decoder": decoder, "denoiser": "none"},
                keys[2:],
            )
            for key, g in d.groupby(keys[2:]):
                t = tag((decoder, name, *key))
                gain("delta/" + t, g["diff"], src)
                up, down = int((g["diff"] > 0).sum()), int((g["diff"] < 0).sum())
                add("n_up/" + t, up, src, str(up))
                add("n_down/" + t, down, src, str(down))

    if {"ld_edn", "ld_indomain"} <= set(summary["denoiser"]):
        for (decoder, kind, snr, T), g in summary.groupby(["decoder", "artifact", "snr_db", "window_s"]):
            w = g.pivot(index="subject", columns="denoiser", values="accuracy")
            gain(f"generic_minus_indomain/{decoder}/{kind}/{snr:g}/{T:g}", w["ld_edn"] - w["ld_indomain"], src)

    def table(name: str) -> pd.DataFrame | None:
        return pd.read_csv(results / name) if (results / name).is_file() else None

    if (t := table("breakdown_by_component.csv")) is not None:
        for r in t.itertuples():
            which = "with_muscle" if r.has_emg else "without_muscle"
            share(
                f"split/{r.decoder}/{r.denoiser}/{r.snr_db:g}/{r.window_s:g}/{which}",
                r.accuracy,
                "breakdown_by_component.csv",
            )
    if (t := table("ablation_simple_fixes.csv")) is not None:
        for (decoder, fix, unit, T), g in t.groupby(["decoder", "fix", "unit_rms", "window_s"]):
            share(
                f"simple/{decoder}/{fix}{'+unit_rms' if unit else ''}/{T:g}",
                g["accuracy"].mean(),
                "ablation_simple_fixes.csv",
            )
        for T, g in t[t["decoder"] == "etrca"].groupby("window_s"):
            w = g.pivot(index="subject", columns=["fix", "unit_rms"], values="accuracy")
            nothing, both = w["none", False], w["lowpass_30", True]
            for fix, unit in w.columns:
                gain(
                    f"simple_gain/{fix}{'+unit_rms' if unit else ''}/{T:g}",
                    w[fix, unit] - nothing,
                    "ablation_simple_fixes.csv",
                )
            gain(f"network_minus_both_simple_fixes/{T:g}", w["ld_edn", False] - both, "ablation_simple_fixes.csv")
            gain(
                f"network_and_scaling_minus_both_simple_fixes/{T:g}",
                w["ld_edn", True] - both,
                "ablation_simple_fixes.csv",
            )
            part = (both - nothing).mean() / (w["ld_edn", False] - nothing).mean()
            share(f"simple_fixes_share_of_network_gain/{T:g}", part, "ablation_simple_fixes.csv")
    if (t := table("ablation_where_to_denoise.csv")) is not None:
        for (kind, cal, live, T), g in t[t["artifact"] != "mixed"].groupby(
            ["artifact", "calibration", "live", "window_s"]
        ):
            share(f"where_{kind}/{cal}/{live}/{T:g}", g["accuracy"].mean(), "ablation_where_to_denoise.csv")
        for (kind, T), g in t[t["artifact"] != "mixed"].groupby(["artifact", "window_s"]):
            w = g.pivot(index="subject", columns=["calibration", "live"], values="accuracy")
            quiet = w["clean", "noisy"] - w["noisy", "noisy"]
            gain(f"quiet_calibration_gain/{kind}/{T:g}", quiet, "ablation_where_to_denoise.csv")
        t = t[t["artifact"] == "mixed"]
        for (snr, cal, live, T), g in t.groupby(["snr_db", "calibration", "live", "window_s"]):
            name = f"{snr:g}/{cal}/{live}/{T:g}"
            share(f"where_at/{name}", g["accuracy"].mean(), "ablation_where_to_denoise.csv")
            for which in ("with_muscle", "without_muscle"):
                share(f"where_split/{name}/{which}", g[f"accuracy_{which}"].mean(), "ablation_where_to_denoise.csv")
        for (snr, T), g in t.groupby(["snr_db", "window_s"]):
            w = g.pivot(index="subject", columns=["calibration", "live"], values="accuracy")
            cal_only, live_only = w["ld_edn", "noisy"], w["noisy", "ld_edn"]
            gain(
                f"calibration_only_minus_live_only/{snr:g}/{T:g}", cal_only - live_only, "ablation_where_to_denoise.csv"
            )
            part = (cal_only - w["noisy", "noisy"]).mean() / (w["ld_edn", "ld_edn"] - w["noisy", "noisy"]).mean()
            share(f"calibration_share_of_gain/{snr:g}/{T:g}", part, "ablation_where_to_denoise.csv")
        t = t[t["snr_db"] == -5]
        for T, g in t.groupby("window_s"):
            w = g.pivot(index="subject", columns=["calibration", "live"], values="accuracy")
            for cal, live in w.columns:
                gain(
                    f"where_gain/{cal}/{live}/{T:g}",
                    w[cal, live] - w["noisy", "noisy"],
                    "ablation_where_to_denoise.csv",
                )
            gain(
                f"quiet_calibration_minus_denoising_both/{T:g}",
                w["clean", "noisy"] - w["ld_edn", "ld_edn"],
                "ablation_where_to_denoise.csv",
            )
        for (cal, live, T), g in t.groupby(["calibration", "live", "window_s"]):
            share(f"where/{cal}/{live}/{T:g}", g["accuracy"].mean(), "ablation_where_to_denoise.csv")
    if (t := table("ablation_harmonics_kept.csv")) is not None:
        for (name, k), g in t.groupby(["denoiser", "harmonic"]):
            share(f"harmonic/{name}/{k}", g["amplitude_kept"].mean(), "ablation_harmonics_kept.csv")
    if (t := table("ablation_xs_training.csv")) is not None:
        for (name, taught, T), g in t.groupby(["denoiser", "trained_on", "window_s"]):
            share(f"xs_training/{name}/{taught.split()[0]}/{T:g}", g["accuracy"].mean(), "ablation_xs_training.csv")
        for T, g in t[t["denoiser"] == "ld_edn"].groupby("window_s"):
            w = g.pivot(index="subject", columns="trained_on", values="accuracy")
            taught_noisy = w["same noise and denoiser"]
            gain(f"borrowed/noisy_minus_clean_teaching/{T:g}", taught_noisy - w["clean"], "ablation_xs_training.csv")
            m = summary[(summary["artifact"] == "mixed") & (summary["snr_db"] == -5) & (summary["window_s"] == T)]
            m = m.pivot(index="subject", columns=["decoder", "denoiser"], values="accuracy")
            best = m["fbcca"].drop(columns="none").mean().idxmax()
            gain(f"borrowed/minus_best_fbcca/{T:g}", taught_noisy - m["fbcca", best], "ablation_xs_training.csv")
            gain(
                f"borrowed/minus_calibrated_plain/{T:g}", taught_noisy - m["etrca", "none"], "ablation_xs_training.csv"
            )
            gain(
                f"borrowed/minus_calibrated_denoised/{T:g}",
                taught_noisy - m["etrca", "ld_edn"],
                "ablation_xs_training.csv",
            )
    if (t := table("ablation_ica_thresholds.csv")) is not None:
        for (snr, thr, rule), g in t.groupby(["snr_db", "hf_ratio_thr", "pop_rule"]):
            where = f"{snr:g}/{thr:g}/{'pop_rule' if rule else 'no_pop_rule'}"
            for decoder in ("fbcca", "etrca"):
                share(f"ica_sweep/{decoder}/{where}", g[decoder].mean(), "ablation_ica_thresholds.csv")
            m = g["n_rejected"].mean()
            add(f"ica_sweep/n_rejected/{where}", m, "ablation_ica_thresholds.csv", f"{m:.1f}", f"{m:.0f}")
    if (t := table("sanity_clean.csv")) is not None:
        for (decoder, T), g in t.groupby(["decoder", "window_s"]):
            share(f"sanity/{decoder}/{T:g}", g["accuracy"].mean(), "sanity_clean.csv")
            add(f"sanity_itr/{decoder}/{T:g}", g["itr_bpm"].mean(), "sanity_clean.csv", f"{g['itr_bpm'].mean():.0f}")
    if (t := table(f"signal_audit_{h['run']}.csv")) is not None:
        for (name, kind, snr), g in t.groupby(["denoiser", "artifact", "snr_db"]):
            m = g["snr_in_band_db"].mean()
            add(
                f"in_band/{name}/{kind}/{snr:g}",
                m,
                f"signal_audit_{h['run']}.csv",
                f"{m:+.1f} dB",
                f"{m:+.0f} dB",
                f"{m:.1f}",
                f"{m:.0f}",
            )
    if (t := table(f"ica_rejections_{h['run']}.csv")) is not None:
        for (name, kind, snr), g in t.groupby(["denoiser", "artifact", "snr_db"]):
            m = g["n_rejected"].mean()
            add(f"ica_rejected/{name}/{kind}/{snr:g}", m, f"ica_rejections_{h['run']}.csv", f"{m:.1f}", f"{m:.0f}")
    checks = results / "dataset_checks.json"
    if checks.is_file():
        for k, v in json.loads(checks.read_text(encoding="utf-8")).items():
            if k.startswith("share_of"):
                share(f"data/{k}", v, "dataset_checks.json")
    if (t := table("latency.csv")) is not None:
        for r in t.itertuples():
            add(
                f"ms/{r.step}",
                r.median_ms,
                "latency.csv",
                f"{r.median_ms:.2f} ms",
                f"{r.median_ms:.1f} ms",
                f"{r.median_ms:.0f} ms",
            )
    (results / "readme_facts.json").write_text(json.dumps(facts, indent=0, ensure_ascii=False), encoding="utf-8")
    return facts


# --------------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------------
def draw_all(summary: pd.DataFrame, h: dict, results: Path, figures: Path, cache_dir: Path, edn_dir: Path) -> None:
    from ssvep_bench import plotting

    plotting.plot_headline(summary, figures / "headline_delta_vs_snr.png", window_s=h["window_s"])
    plotting.plot_acc_vs_window(summary, [("clean", CLEAN_SNR), ("mixed", h["snr_db"])], figures / "acc_vs_window.png")
    best = h["etrca_within_best_denoiser"]
    plotting.plot_itr_heatmaps(
        summary, [("fbcca", "none"), ("fbcca", best), ("etrca", "none"), ("etrca", best)], figures / "itr_heatmaps.png"
    )
    if {"eog", "emg", "pop", "drift"} <= set(summary["artifact"]):
        plotting.plot_artifact_type_ablation(summary, figures / "artifact_type_ablation.png")
    plotting.plot_sanity_clean(
        summary, figures / "sanity_clean.png", published=[("etrca", 0.5, 0.794), ("etrca", 1.0, 0.936)]
    )
    studies = [results / f"ablation_{n}.csv" for n in ("where_to_denoise", "simple_fixes", "xs_training")]
    if all(p.is_file() for p in studies):
        plotting.plot_ways_back(*(pd.read_csv(p) for p in studies), summary, figures / "ways_back.png")
    if any(cache_dir.glob("S*.npz")) and edn_dir.is_dir():
        draw_gallery(figures / "artifact_gallery.png", cache_dir, edn_dir)


def draw_gallery(path: Path, cache_dir: Path, edn_dir: Path, snr: float = -5.0) -> None:
    """One trial of one person, with each artifact on it, before and after the filter.

    The trial is the quietest one (smallest slow wave at Oz) of the first person in the list, so that what is
    added stands out from what was there.
    """
    from ssvep_bench.config import OCC_IDX, OZ, PAD
    from ssvep_bench.data.artifacts import inject, load_pools, trial_rng
    from ssvep_bench.evaluation import CachedBenchmark, load_long_trials
    from ssvep_bench.plotting import plot_artifact_gallery
    from ssvep_bench.preprocessing import apply_filter_bank, design_filter_bank

    source = CachedBenchmark(cache_dir)
    subject = source.subjects[0]
    X, y, block = load_long_trials(source, subject)
    pools, fb = load_pools(edn_dir, "test"), design_filter_bank(n_bands=1)
    slow = X[:, OZ] - apply_filter_bank(X[:, [OZ]], fb)[0, :, 0]
    i = int(slow.std(axis=1).argmin())
    x = X[i]
    noisy = {}
    for kind in ("drift", "eog", "pop", "emg"):
        for rep in range(200):  # draw until the event is visible: a pop on Oz, a blink inside the window
            z, meta = inject(
                x, kind, snr, pools, trial_rng(20261223, subject, int(block[i]), int(y[i]), snr, rep, kind)
            )
            added = (z - x)[OZ]
            peak = int(np.abs(added - np.median(added)).argmax())
            inside = PAD + 60 < peak < PAD + 170
            if kind in ("drift", "emg") or (inside and (kind == "eog" or meta["pop"]["channel"] == OZ)):
                break
        noisy[kind] = z
    filtered = {k: apply_filter_bank(z[OCC_IDX], fb)[0, OZ] for k, z in {**noisy, "clean": x}.items()}
    plot_artifact_gallery(x[OZ], {k: z[OZ] for k, z in noisy.items()}, filtered, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="default", help="which run to draw: summary_{name}.csv")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/benchmark")
    p.add_argument("--edn-dir", type=Path, default=ROOT / "data/raw/eegdenoisenet")
    p.add_argument("--headline", action="store_true", help="write headline.json")
    p.add_argument("--all", action="store_true", help="headline and every figure")
    p.add_argument("--readme", action="store_true", help="rewrite the generated blocks of README.md")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    summary = pd.read_csv(args.results_dir / f"summary_{args.name}.csv")
    effect = pd.read_csv(args.results_dir / "stats_denoise_effect.csv")
    manifest = args.results_dir / "run_manifest.json"
    run = json.loads(manifest.read_text(encoding="utf-8")).get(args.name, {}) if manifest.is_file() else {}
    h = finite(headline(summary, effect, args.name, run))
    (args.results_dir / "headline.json").write_text(json.dumps(h, indent=1), encoding="utf-8")
    log.info(headline_sentence(h))
    if args.all:
        draw_all(summary, h, args.results_dir, args.figures_dir, args.cache_dir, args.edn_dir)
        log.info("figures -> %s", args.figures_dir)
    if args.readme:
        build_facts(summary, h, args.results_dir)
        readme = ROOT / "README.md"
        text = readme.read_text(encoding="utf-8")
        text = replace_block(text, "HEADLINE", headline_sentence(h))
        text = replace_block(text, "TABLE", key_table(summary, h))
        if (args.results_dir / "latency.csv").is_file():
            text = replace_block(text, "LATENCY", latency_table(args.results_dir))
        readme.write_text(text, encoding="utf-8")
        log.info("README.md updated")


if __name__ == "__main__":
    main()

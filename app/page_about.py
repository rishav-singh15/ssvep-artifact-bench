"""Method, limits, sources. The limits come straight out of the README, so the two cannot drift apart."""

from __future__ import annotations

import re

import streamlit as st

from app.data_access import REPO_URL, ROOT, load_json


@st.cache_data
def readme_section(title: str) -> str:
    """The text under a '## title' heading of the README, or an empty string."""
    path = ROOT / "README.md"
    if not path.is_file():
        return ""
    match = re.search(rf"^## {re.escape(title)}\s*\n(.*?)(?=^## |\Z)", path.read_text(encoding="utf-8"), re.M | re.S)
    return match.group(1).strip() if match else ""


def render() -> None:
    st.title("About, and where to be careful")
    st.markdown(
        "**How a trial travels through the benchmark.** A clean 1.4-second recording gets an artifact added at a set "
        "level. A denoiser tries to undo it. The result goes through five band-pass filters, a decision window is cut "
        "out, and a decoder picks one of 40 targets. Chance is 2.5%."
    )
    st.subheader("Limits")
    st.markdown(readme_section("Limits") or "See the README.")
    st.subheader("Data")
    st.markdown(
        "- **EEG:** Wang, Chen, Gao and Gao (2017), *A Benchmark Dataset for SSVEP-Based Brain–Computer Interfaces*, "
        "[doi:10.1109/TNSRE.2016.2627556](https://doi.org/10.1109/TNSRE.2016.2627556). CC BY 4.0. The demo page uses "
        "two of its subjects, cropped to 16 channels and 1.4 s.\n"
        "- **Blinks and muscle noise:** Zhang et al. (2021), *EEGdenoiseNet*, "
        "[doi:10.1088/1741-2552/ac2bf8](https://doi.org/10.1088/1741-2552/ac2bf8). MIT licence."
    )
    manifest = load_json("run_manifest.json")
    if manifest:
        name = next((n for n in ("default", "quick", "smoke") if n in manifest), next(iter(manifest)))
        m = manifest[name]
        with st.expander("Details of the run behind these pages"):
            st.json(
                {
                    k: m.get(k)
                    for k in ("n_subjects", "artifact_source", "denoisers_run", "denoisers_not_run", "reductions",
                              "wall_minutes", "versions", "source_fingerprint", "git_commit")
                }
            )  # fmt: skip
    st.markdown(
        f"Built by Rishav Singh, [github.com/rishav-singh15](https://github.com/rishav-singh15). Code: [{REPO_URL}]({REPO_URL}), MIT licence."
    )

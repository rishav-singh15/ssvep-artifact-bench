"""Do the numbers in the texts still match the results?

    python scripts/check_numbers.py

A paragraph that quotes results ends with a comment that readers never see:

    Accuracy rose from 12.3% to 45.6%.
    <!-- facts: acc/etrca/none/mixed/-5/0.6, acc/etrca/ld_indomain/mixed/-5/0.6 -->

This script looks every named fact up in results/readme_facts.json and checks that each result-like number in the
paragraph is one of them. If an experiment is rerun and a number moves, the stale sentence is reported.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXTS = ("README.md", "docs/findings.md")
GENERATED = re.compile(r"<!-- (HEADLINE|TABLE|LATENCY):START -->.*?<!-- \1:END -->", re.S)
FACTS = re.compile(r"<!--\s*facts:(.*?)-->", re.S)
# Percentages, "points", rates and milliseconds are results. Plain counts and years are not looked at.
NUMBER = re.compile(r"(?<![\w.])([+−]?\d+(?:\.\d+)?)(?=\s?(?:%|points?\b|bits/min|ms\b))")
# Numbers of the design, not of the outcome.
DESIGN = {"95", "2.5", "50", "70", "20", "100", "60", "15"}


def paragraphs(text: str) -> list[str]:
    text = GENERATED.sub("", text)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def check(path: Path, facts: dict[str, dict]) -> list[str]:
    """Problems found in one file, as sentences."""
    problems = []
    for p in paragraphs(path.read_text(encoding="utf-8")):
        names = [n.strip() for block in FACTS.findall(p) for n in block.replace("\n", " ").split(",") if n.strip()]
        for n in names:
            if n not in facts:
                problems.append(f"{path.name}: there is no fact called {n!r}")
        allowed = {re.match(r"[+−]?\d+(?:\.\d+)?", t).group(0) for n in names if n in facts for t in facts[n]["texts"]}
        visible = re.sub(r"\]\(\S+?\)", "]", re.sub(r"<!--.*?-->", "", p, flags=re.S))  # no comments, no link targets
        for number in NUMBER.findall(visible):
            if number not in allowed and number not in DESIGN:
                start = " ".join(visible.split()[:9])
                problems.append(f"{path.name}: {number} in the paragraph '{start} …' matches none of its facts")
    return problems


def check_all(root: Path = ROOT) -> list[str]:
    facts = json.loads((root / "results/readme_facts.json").read_text(encoding="utf-8"))
    return [msg for t in TEXTS if (root / t).is_file() for msg in check(root / t, facts)]


if __name__ == "__main__":
    found = check_all()
    print("\n".join(found) or "every quoted result matches")
    sys.exit(1 if found else 0)

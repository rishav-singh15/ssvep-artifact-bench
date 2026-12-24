import importlib.util
import json

import pytest
from conftest import ROOT

spec = importlib.util.spec_from_file_location("check_numbers", ROOT / "scripts" / "check_numbers.py")
check_numbers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_numbers)

FACTS = {"a": {"texts": ["12.3%", "12%", "12.3"]}, "b": {"texts": ["+4.0", "4.0"]}}


@pytest.mark.parametrize(
    "text, n_problems",
    [
        ("Accuracy was 12.3%.\n<!-- facts: a -->", 0),
        ("Accuracy was 12.4%.\n<!-- facts: a -->", 1),  # stale
        ("Accuracy was 12.3%.", 1),  # no source given
        ("It gained 4.0 points (95% interval).\n<!-- facts: b -->", 0),
        ("Accuracy was 12%.\n<!-- facts: a, c -->", 1),  # c does not exist
        ("In 2017, 35 people took part.", 0),
        ("<!-- TABLE:START -->\n| 99.9% |\n<!-- TABLE:END -->", 0),
    ],
)
def test_the_checker(tmp_path, text, n_problems):
    (tmp_path / "x.md").write_text(text, encoding="utf-8")
    assert len(check_numbers.check(tmp_path / "x.md", FACTS)) == n_problems


def test_every_number_we_quote_is_a_result():
    if not (ROOT / "results" / "readme_facts.json").is_file():
        pytest.skip("no results yet")
    assert check_numbers.check_all() == []


def test_headline_block_matches_headline_json():
    path = ROOT / "results" / "headline.json"
    if not path.is_file():
        pytest.skip("no results yet")
    h = json.loads(path.read_text())
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = text.split("<!-- HEADLINE:START -->")[1].split("<!-- HEADLINE:END -->")[0]
    for key in ("etrca_within_none_acc", "etrca_within_best_acc", "fbcca_none_acc", "fbcca_best_acc"):
        assert f"{100 * h[key]:.1f}%" in block

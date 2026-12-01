"""The generated tables of docs/results.md rebuild, from what is stored, to exactly what the report shows.

Reads data/report/ (the slim inputs written by scripts/export_report.py, kept in git) and evals/results/, so it
runs from a fresh clone. Nothing is run through a model.
"""
import re
import sys

import pytest

from finetune import REPORT, ROOT
from finetune.report import DOC

sys.path.insert(0, str(ROOT / "scripts"))

pytestmark = pytest.mark.skipif(not REPORT.exists(), reason="data/report/ is not here: run scripts/export_report.py")


def block(marker: str) -> str:
    """The lines of docs/results.md between a pair of markers."""
    doc = DOC.read_text()
    i, j = doc.index(f"<!-- {marker}:start"), doc.index(f"<!-- {marker}:end -->")
    return doc[doc.index("\n", i) + 1:j].rstrip("\n")


def numbers(text: str) -> list[str]:
    """Every number shown in a block, in order (cell colours left out)."""
    return re.findall(r"[−+]?\d[\d,]*(?:\.\d+)?%?", re.sub(r"<[^>]*>", " ", text))


def same(marker: str, rebuilt: str):
    shown = block(marker)
    assert numbers(rebuilt) == numbers(shown), f"a number of the {marker} block changed"
    assert rebuilt == shown, f"the {marker} block changed (no number did): rerun the script that writes it"


def test_the_tables_of_the_arms_regenerate():
    import main_arms
    for marker, rebuilt in main_arms.tables().items():
        same(marker, rebuilt)


def test_the_breakdowns_regenerate():
    import breakdowns
    same("breakdowns", breakdowns.build())

"""docs/SIMULATION_SETUP.md and its figures held to the code and the configuration files (issue sonar-fbv4). Pure Python:
no compiled module, no simulation."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("matplotlib")
_spec = importlib.util.spec_from_file_location("simulation_setup_diagrams", ROOT / "tools" / "simulation_setup_diagrams.py")
D = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("simulation_setup_diagrams", D)
_spec.loader.exec_module(D)
SOURCE = (ROOT / "tools" / "simulation_setup_diagrams.py").read_text(encoding="utf-8")
DOC = (ROOT / "docs" / "SIMULATION_SETUP.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", sorted(D.CODE_NAMES))
def test_every_code_name_on_a_figure_is_defined_or_called_in_the_file_named(name):
    text = (ROOT / D.CODE_NAMES[name]).read_text(encoding="utf-8")
    assert re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", text), (name, D.CODE_NAMES[name])


def test_every_code_name_listed_is_printed_by_some_figure():
    body = SOURCE.split("CODE_NAMES = {", 1)[1].split("\n}\n", 1)[1]        # the source after the table itself
    for name in D.CODE_NAMES:
        assert name in body, name


def test_every_figure_is_committed_and_shown_in_a_document():
    shown = DOC + (ROOT / "docs" / "SYSTEM_SUMMARY.md").read_text(encoding="utf-8") + \
        (ROOT / "docs" / "handoff" / "TESTS.md").read_text(encoding="utf-8")
    for name in D.FIGURES:
        assert (ROOT / "docs" / "simulation_setup" / f"{name}.png").is_file(), name
        assert f"simulation_setup/{name}.png" in shown, name
    assert set(D.DRAW) == set(D.FIGURES)


def test_the_worked_examples_are_read_from_the_configuration_files():
    assert D.fill_doc(DOC) == DOC, "docs/SIMULATION_SETUP.md's worked examples are stale: run tools/simulation_setup_diagrams.py --doc"
    families = {D.S.FAMILY[D.scenario(n)["_sonar"]["mode"]] for _, n in D.EXAMPLES}
    assert families == {"FLS", "SAS", "long-range"}
    assert "Mills cross" in D.S.sonar_type(D.scenario(D.EXAMPLES[0][1])["_sonar"])


def test_the_validation_map_names_only_test_files_that_exist():
    for name in D.VALIDATION_TESTS:
        assert (ROOT / "tests" / "python" / name).is_file(), name
    kinds = {k for _, checks in D.VALIDATION for _, k in checks}
    assert kinds <= {"program", "data", "analytic", "own", "none"}


def test_the_lever_arms_drawn_are_the_sonar_files_own():
    # the picture's positions against the sonar files: counts and the three-row face's row heights
    fls = D.S.sonar_config("fls_120k_cross")
    assert len(D.positions(fls)) == int(D.S._array(fls)["count"])
    face = D.S.sonar_config("popoto_long_range_3row")
    p = D.positions(face)
    rows = D.S._array(face)["rows"]
    assert len(p) == len(rows) * int(D.S._array(face)["count"])
    assert sorted({round(-z, 6) for z in p[:, 2]}) == sorted(round(float(r["up"]), 6) for r in rows)

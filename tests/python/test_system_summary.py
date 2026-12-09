"""docs/SYSTEM_SUMMARY.md and docs/system_summary.json held to the tree (issue sonar-fbv4). Pure Python: the tool reads
the configuration files without the compiled module, so these run on a machine without the C++ build."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("system_summary", ROOT / "tools" / "system_summary.py")
S = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("system_summary", S)
_spec.loader.exec_module(S)


@pytest.fixture(scope="module")
def rows():
    return S.scenarios()


def test_the_tool_leaves_no_stand_in_package_behind(rows):
    # Without the compiled module the tool loads gpusonar.config/.environment under a stand-in package; it must not be
    # left in sys.modules for the rest of a test process.
    for name, mod in sys.modules.items():
        if name == "gpusonar" or name.startswith("gpusonar."):
            assert mod not in S._STUB.values(), name


def test_every_generated_block_of_the_document_is_what_the_tree_gives(rows):
    doc = S.DOC.read_text(encoding="utf-8")
    assert S.fill(doc, S.render_blocks(rows)) == doc, "docs/SYSTEM_SUMMARY.md is stale: run tools/system_summary.py"


def test_the_committed_json_is_what_the_tree_gives(rows):
    want = json.dumps(S.build_json(rows), indent=1, sort_keys=True) + "\n"
    assert S.JSON_OUT.read_text(encoding="utf-8") == want, "docs/system_summary.json is stale: run tools/system_summary.py"


@pytest.mark.parametrize("eid", sorted(S.EVIDENCE))
def test_every_evidence_line_is_still_in_the_code(eid):
    S._evidence_line(eid)                      # raises when a pattern is gone (or an "absent" one has appeared)


def test_every_cell_and_finding_cites_only_known_evidence():
    cited = set()
    for _g, _f, cells, note in S.CAPABILITIES:
        for text in list(cells.values()) + [note]:
            cited |= set(re.findall(r"\bE\d+\b", text))
        assert set(cells) == set(S.TIERS), _f
    for _f, cells, note in S.CHAIN:
        for text in list(cells.values()) + [note]:
            cited |= set(re.findall(r"\bE\d+\b", text))
    for _t, ev, what, fix, status in S.FINDINGS:
        assert ev and what and fix and status
        cited |= set(ev) | set(re.findall(r"\bE\d+\b", what))
    assert cited <= set(S.EVIDENCE), sorted(cited - set(S.EVIDENCE))


def test_one_row_per_scenario_file_and_the_tier_counts_add_up(rows):
    files = sorted(p.stem for p in (ROOT / "configs" / "scenarios").glob("*.yaml"))
    assert [r["name"] for r in rows] == files
    assert all(r["tier"] in S.TIERS for r in rows)
    assert sum(1 for r in rows if r["tier"] == "eigenray") == sum(
        1 for r in rows if r["paths_by"] == "ours (paths: own)") == 70   # 66 before sonar-pygu's three option twins and sonar-iiql's unmeasured-profile scene; 40 before wave 10's 26 eigenray scenes (sonar-h8wx 9, sonar-pavk 16, sonar-z25q 1); 35 before sonar-umqd's five eigenray twins
    assert sum(1 for r in rows if r["tier"] == "eigenray3d") == sum(
        1 for r in rows if r["paths_by"].startswith("Bellhop") or r["paths_by"] == "ours (paths: own3d)")   # own3d: sonar-0r95


def test_every_scenario_has_its_four_committed_views(rows):
    missing = [(r["name"], k) for r in rows for k, ok in r["views"].items() if not ok]
    assert not missing, missing


def test_no_shipped_scene_drops_its_profile_silently(rows):
    # The owner's "no thermocline for FLS": every scene with a profile runs a tier that uses it. A new scene that puts a
    # profile under free_field / image_source / sediment fails here (the code itself does not refuse it: finding 1).
    assert [r["name"] for r in rows if r["ssp_acts"].startswith("NO")] == []


def test_the_owner_answer_counts_the_scenes_on_bellhop_paths(rows):
    doc = S.DOC.read_text(encoding="utf-8")
    n2 = sum(1 for r in rows if r["tier"] == "eigenray" and r["paths_by"] == "ours (paths: own)")
    n3 = sum(1 for r in rows if r["tier"] == "eigenray3d" and r["paths_by"].startswith("Bellhop3D"))
    n3own = sum(1 for r in rows if r["tier"] == "eigenray3d" and r["paths_by"] == "ours (paths: own3d)")   # sonar-0r95
    assert n2 == 70 and n3 + n3own == sum(1 for r in rows if r["tier"] == "eigenray3d")
    assert f"{n3} of the {len(rows)} scenarios use" in doc and f"({n2} + {n3}," in doc


def test_the_new_documents_are_linked_from_the_read_first_lists():
    for path in ("README.md", "CLAUDE.md", "AGENTS.md", "docs/handoff/README.md", "docs/ARCHITECTURE.md"):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert "SYSTEM_SUMMARY.md" in text and "SIMULATION_SETUP.md" in text, path


def test_claude_and_agents_read_first_lists_are_mirrored():
    def read_first(path):
        text = (ROOT / path).read_text(encoding="utf-8")
        return text.split("## Read first", 1)[1].split("\n## ", 1)[0]
    assert read_first("CLAUDE.md") == read_first("AGENTS.md")


def test_no_scenario_is_left_in_the_seabed_frame(rows):
    """sonar-x1jp (D-352): the tool's own count of seabed-origin scenes (platform at z < 0, z = 0 at the bed) is 0; it was 22
    before the re-frame (tests/python/test_surface_frame.py holds the frame for every scenario)."""
    assert [r["name"] for r in rows if any("seabed-origin" in n for n in r["notes"])] == []

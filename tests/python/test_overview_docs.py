"""The overview documents against the tree (documentation sweep of 2026-12-04, sonar-ho7w).

Each test holds a class of staleness the sweep found and no other test caught:

- a propagation tier the code has (`sim/propagation.py`) missing from a document or diagram that lists the tiers (the
  `refracted` tier of D-332 was missing from docs/FUTURE_WORK.md, docs/ARCHITECTURE.md, docs/CONFIGURATION.md and
  the simulation-chain diagram);
- a GPU job mode of `tools/gpu_job.sh` missing from the list CLAUDE.md and AGENTS.md give (four were);
- an issue marked open in docs/FUTURE_WORK.md section 4 that the tracker export says is closed (`sonar-pup`, D-308);
- a package label cited in the overview documents that was never filed in the tracker (18 of them, D-314);
- the repository README stating an old scenario, sonar or FLS-deployment count (it said 112 scenarios);
- a repository path named in an overview document that is not in the tree, a decision number cited that does not
  exist (none found on 2026-12-04: these two guard, they did not fail before the sweep).
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

OVERVIEW = ["README.md", "CLAUDE.md", "AGENTS.md", "docs/ARCHITECTURE.md", "docs/HANDOFF.md", "docs/FUTURE_WORK.md",
            "docs/POPOTO_PHYSICS_PRIMER.md", "docs/HYDROPHONE_LAYOUTS.md", "docs/SCENARIO_ATLAS.md", "docs/SCENARIOS.md",
            "docs/CONFIGURATION.md", "docs/METAL.md", "docs/NIX.md", "docs/RECORD_FORMAT.md", "docs/JETSON.md",
            "docs/ASSUMPTIONS_AND_REFERENCES.md"] + \
           [f"docs/handoff/{n}" for n in ("README.md", "SOFTWARE.md", "SIMULATION.md", "TESTS.md", "HARDWARE.md",
                                           "EXAMPLES.md", "OUTPUTS.md")]


def code_tiers() -> list[str]:
    src = (ROOT / "python" / "gpusonar" / "sim" / "propagation.py").read_text(encoding="utf-8")
    tiers = re.findall(r'if tier == "(\w+)":', src)
    assert len(tiers) >= 6 and "refracted" in tiers, tiers
    return tiers


@pytest.mark.parametrize("name", ["docs/FUTURE_WORK.md", "docs/ARCHITECTURE.md", "docs/CONFIGURATION.md",
                                  "docs/ASSUMPTIONS_AND_REFERENCES.md", "docs/handoff/SIMULATION.md"])
def test_every_propagation_tier_is_named_where_the_tiers_are_listed(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    missing = [t for t in code_tiers() if f"`{t}`" not in text]
    assert missing == [], f"{name} lists the tiers without {missing}"


def test_the_readme_names_the_opt_in_tiers():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "`eigenray3d`" in text and "`refracted`" in text


def test_the_simulation_chain_diagram_draws_every_tier():
    src = (ROOT / "tools" / "architecture_diagrams.py").read_text(encoding="utf-8")
    body = src.split("def draw_simulation_chain", 1)[1].split("\ndef ", 1)[0]
    drawn = re.findall(r'\(\s*"(\w+)",\s*"[^"]*",\s*(?:BLUE|ORANGE)\)', body.split("tiers = [", 1)[1].split("]", 1)[0])
    assert sorted(drawn) == sorted(code_tiers())
    assert f'"{len(code_tiers())} Propagation Tiers' in body


def gpu_job_modes() -> set[str]:
    src = (ROOT / "tools" / "gpu_job.sh").read_text(encoding="utf-8")
    return set(re.findall(r'GPUSONAR_JOB:-tests\}" = "(\w+)"', src))


@pytest.mark.parametrize("name", ["CLAUDE.md", "AGENTS.md"])
def test_the_agent_files_list_every_gpu_job_mode(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    listed = re.search(r"GPUSONAR_JOB=([a-z0-9|]+)`", text)
    assert listed, name
    assert set(listed.group(1).split("|")) == gpu_job_modes()


def tracker_status() -> dict:
    path = ROOT / ".beads" / "issues.jsonl"
    if not path.is_file():
        pytest.skip("no tracker export in this checkout")
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[d["id"]] = d.get("status")
    return out


def test_future_work_section_4_marks_no_closed_issue_open():
    status = tracker_status()
    text = (DOCS / "FUTURE_WORK.md").read_text(encoding="utf-8")
    sec = text.split("## 4. ", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| \*\*3\.\d+\*\* \| `(sonar-[a-z0-9]+)` \(\*\*(open|closed)\*\*", sec, re.M)
    assert len(rows) == 13
    wrong = [(i, said) for i, said in rows if i in status and (status[i] == "closed") != (said == "closed")]
    assert wrong == []


# Package labels cited for D-298 to D-313 that were never filed in the tracker (D-314; listed in the 2026-12-04 sweep).
# docs/DECISIONS.md is append-only and keeps them; the task documents of those packages keep them as written.
NEVER_FILED = ["sonar-cbu9", "sonar-vfxf", "sonar-gmlv", "sonar-rwst", "sonar-8n59", "sonar-b2yu", "sonar-6wzk",
               "sonar-jgln", "sonar-e2hj", "sonar-bgz7", "sonar-jqzq", "sonar-efxb", "sonar-4h5q", "sonar-t6rm",
               "sonar-jyob", "sonar-eohx", "sonar-izl7", "sonar-668r"]
LABEL_DOCS = OVERVIEW + ["docs/STATUS.md", "docs/OPEN_SOURCE.md", "docs/REFERENCES.md", "docs/PHYSICS_NOTES.md",
                         "tools/architecture_diagrams.py"]


@pytest.mark.parametrize("name", LABEL_DOCS)
def test_no_overview_document_cites_a_never_filed_issue(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    found = [i for i in NEVER_FILED if re.search(rf"\b{i}\b", text)]
    assert found == [], f"{name} cites {found}: cite the decision instead"
    status = tracker_status()
    assert not any(i in status for i in NEVER_FILED), "an id listed as never filed is in the tracker: drop it here"


def tree_counts() -> dict:
    sonars = [p.stem for p in (ROOT / "configs" / "sonars").glob("*.yaml")]
    deploy = [p.stem for p in (ROOT / "configs" / "deploy").glob("*.yaml")]
    return {"scenarios": len(list((ROOT / "configs" / "scenarios").glob("*.yaml"))),
            "base_sonars": len([s for s in sonars if not s.endswith("_clocks")]),
            "fls_deploy": len([d for d in deploy if d.startswith("fls_") or d in ("l12_5d", "p4_2v")])}


def test_the_readme_states_the_tree_counts():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    c = tree_counts()
    for a, b in re.findall(r"all (\d+) of (\d+) scenarios", text):
        assert int(a) == int(b) == c["scenarios"]
    assert {int(n) for n in re.findall(r"all (\d+) scenarios", text)} == {c["scenarios"]}
    assert {int(n) for n in re.findall(r"all (\d+) base sonars", text)} == {c["base_sonars"]}
    assert {int(n) for n in re.findall(r"including (\d+) FLS deploy files", text)} == {c["fls_deploy"]}
    assert {int(n) for n in re.findall(r"the (\d+) scenarios \(`docs/SCENARIOS.md`", text)} == {c["scenarios"]}


# Paths that are named on purpose but are not in a checkout: build outputs (git-ignored) and licensed downloads.
NOT_IN_A_CHECKOUT = ("python/gpusonar/_bin", "docs/refs/")
PATH_RE = re.compile(r"`((?:docs|tools|configs|python|libs|tests|apps|cmake|nix)/[A-Za-z0-9_./-]+)`")


@pytest.mark.parametrize("name", OVERVIEW)
def test_every_repository_path_named_in_an_overview_document_exists(name):
    missing = []
    for path in PATH_RE.findall((ROOT / name).read_text(encoding="utf-8")):
        path = path.rstrip(".,:;/")
        if path.startswith(NOT_IN_A_CHECKOUT) or "*" in path or "<" in path:
            continue
        if not (ROOT / path).exists():
            missing.append(path)
    assert missing == [], f"{name} names paths not in the tree: {missing}"


@pytest.mark.parametrize("name", OVERVIEW + ["docs/STATUS.md"])
def test_every_decision_cited_exists(name):
    decided = {int(n) for n in re.findall(r"^### D-(\d+)\b", (DOCS / "DECISIONS.md").read_text(encoding="utf-8"), re.M)}
    cited = {int(n) for n in re.findall(r"\bD-(\d{1,3})\b", (ROOT / name).read_text(encoding="utf-8"))}
    assert sorted(cited - decided) == []

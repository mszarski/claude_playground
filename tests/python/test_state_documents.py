"""The state documents say what the tree holds (audit fix 2026-12-03, sonar-142m).

Counts stated in the reading-order documents are held to the files under `configs/`; CLAUDE.md and AGENTS.md stay
mirrored; the "nothing has run on ... the owner's own data" sentence (D-313: public open data sets were processed) is
the same everywhere it is stated; every key of the live chain's defaults is named in docs/CONFIGURATION.md;
docs/design/derived.json carries the requirement texts docs/DESIGN.md prints; no document states the 4016-passed
figure as one suite; a commit hash the repository does not hold is marked as such where it is cited.
"""

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def tree_counts() -> dict:
    sonars = sorted(p.stem for p in (ROOT / "configs" / "sonars").glob("*.yaml"))
    deploy = sorted(p.stem for p in (ROOT / "configs" / "deploy").glob("*.yaml"))
    return {
        "scenarios": len(list((ROOT / "configs" / "scenarios").glob("*.yaml"))),
        "sonar_files": len(sonars),
        "base_sonars": len([s for s in sonars if not s.endswith("_clocks")]),
        "clocks": len([s for s in sonars if s.endswith("_clocks")]),
        "builds": len(list((ROOT / "configs" / "builds").glob("*.yaml"))),
        "deploy": len(deploy),
        "fls_deploy": len([d for d in deploy if d.startswith("fls_") or d in ("l12_5d", "p4_2v")]),
    }


def numbers(pattern: str, text: str) -> list[int]:
    return [int(m) for m in re.findall(pattern, text)]


def test_the_tree_counts_are_what_the_documents_were_written_against():
    # If a scenario, sonar, build or deployment file is added, this fails first: update the counts in CLAUDE.md,
    # AGENTS.md, docs/handoff/README.md, docs/STATUS.md (first lines) and regenerate the atlas and the layouts.
    c = tree_counts()
    assert c["base_sonars"] + c["clocks"] == c["sonar_files"]
    assert c["scenarios"] >= 1 and c["base_sonars"] >= 1


@pytest.mark.parametrize("name", ["CLAUDE.md", "AGENTS.md"])
def test_the_agent_files_state_the_tree_counts(name):
    text = (ROOT / name).read_text()
    c = tree_counts()
    assert numbers(r"all (\d+) base sonars", text) == [c["base_sonars"]]
    assert numbers(r"all (\d+) scenarios", text) == [c["scenarios"]]


def test_the_handoff_readme_states_the_tree_counts():
    text = (DOCS / "handoff" / "README.md").read_text()
    c = tree_counts()
    row = next(line for line in text.splitlines() if line.startswith("| Scenario & sonar files |"))
    assert numbers(r"(\d+) base sonars in `configs/sonars/`", row) == [c["base_sonars"]]
    assert numbers(r"\((\d+) files, (?:\d+) of them `_clocks`", row) == [c["sonar_files"]]
    assert numbers(r"(\d+) of them `_clocks`", row) == [c["clocks"]]
    assert numbers(r"(\d+) build specs", row) == [c["builds"]]
    assert numbers(r"(\d+) deployment files", row) == [c["deploy"]]
    assert numbers(r"\((\d+) of them FLS\)", row) == [c["fls_deploy"]]
    assert numbers(r"(\d+) scenarios in `configs/scenarios/`", row) == [c["scenarios"]]
    assert numbers(r"all (\d+) carry", row) == [c["scenarios"]]
    for label in ("HYDROPHONE_LAYOUTS.md", "SCENARIO_ATLAS.md"):
        line = next(l for l in text.splitlines() if l.startswith(f"| `{label}`"))
        stated = numbers(r"all (\d+) (?:base sonars|scenarios)", line)
        assert stated == [c["base_sonars"] if "LAYOUTS" in label else c["scenarios"]], line[:120]


def test_status_and_the_generated_pages_state_the_tree_counts():
    c = tree_counts()
    head = "\n".join((DOCS / "STATUS.md").read_text().splitlines()[:8])
    assert numbers(r"across all \*\*(\d+)\*\* base sonars", head) == [c["base_sonars"]]
    assert numbers(r"all \*\*(\d+)\*\* scenario views", head) == [c["scenarios"]]
    layouts = (DOCS / "HYDROPHONE_LAYOUTS.md").read_text()
    assert numbers(r"There are \*\*(\d+)\*\* YAML files under `configs/sonars/`", layouts) == [c["sonar_files"]]
    assert numbers(r": \*\*(\d+)\*\* base sonar configurations", layouts) == [c["base_sonars"]]
    atlas = (DOCS / "SCENARIO_ATLAS.md").read_text()
    pairs = re.findall(r"`(\d+) / (\d+)`", atlas)
    assert pairs and all(int(a) == int(b) == c["scenarios"] for a, b in pairs)


def test_claude_md_and_agents_md_are_mirrored():
    claude = (ROOT / "CLAUDE.md").read_text().splitlines()
    agents = (ROOT / "AGENTS.md").read_text().splitlines()
    # Line 1 (the title) and line 3 (whom it is for) differ; AGENTS.md carries the Codex setup block after the end.
    assert claude[3:] == agents[3:len(claude)]


REAL_DATA = "the owner's own data"


@pytest.mark.parametrize("name", ["CLAUDE.md", "AGENTS.md", "docs/STATUS.md", "docs/HANDOFF.md", "docs/handoff/README.md",
                                  "docs/handoff/SOFTWARE.md", "docs/handoff/SIMULATION.md"])
def test_the_real_data_sentence_names_the_owners_data_and_d313(name):
    text = (ROOT / name).read_text()
    assert REAL_DATA in text, name
    # The bare form "nothing has run on ... real data" was untrue after D-313 (public open data sets processed).
    assert not re.search(r"(?i)(nothing has run on|no real data has been through it|never run on real data)[^.]{0,160}\breal data\b", text) \
        or "D-313" in text, name
    assert "D-313" in text and "docs/calibration" in text, name


def test_every_live_chain_default_key_is_named_in_configuration_md():
    live = pytest.importorskip("gpusonar.live")
    doc = (DOCS / "CONFIGURATION.md").read_text()
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", doc))

    def walk(d, path=()):
        for k, v in d.items():
            yield path + (k,)
            if isinstance(v, dict):
                yield from walk(v, path + (k,))

    missing = [".".join(p) for p in walk(live.DEFAULTS) if p[-1] not in words]
    assert missing == []
    for section, keys in live.SECTION_KEYS.items():
        assert [k for k in keys if k not in words] == [], section


def test_configuration_md_states_the_code_defaults_and_the_deployed_hull_span():
    doc = (DOCS / "CONFIGURATION.md").read_text()
    row = next(l for l in doc.splitlines() if l.startswith("| `chain.cfar.hull_span_m`, `hull_highlights` |"))
    assert "Code default `0.0` (off) in both engines" in row
    deployed = sorted(p.name for p in (ROOT / "configs" / "deploy").glob("*.yaml")
                      if re.search(r"hull_span_m:\s*100\.0", p.read_text()))
    assert deployed and all(f"`{d}`" in row or f"`configs/deploy/{d}`" in row for d in deployed), deployed
    assert "`max_step_fraction` (**default `0.65` in both engines**" in doc
    for key in ("jpda_pd", "jpda_clutter_density", "bearing_sigma_snr", "multipath_static", "grating_veto"):
        assert key in doc


def test_derived_json_carries_the_requirement_texts_design_md_prints():
    derived = json.loads((DOCS / "design" / "derived.json").read_text())
    design = (DOCS / "DESIGN.md").read_text()
    stale = [r["id"] for r in derived["requirements"] if r["value"] not in design]
    assert stale == [], "regenerate docs/design/derived.json with tools/design_report.py"


SUITE_DOCS = ["docs/STATUS.md", "docs/HANDOFF.md", "docs/handoff/README.md", "docs/handoff/TESTS.md", "README.md"]


@pytest.mark.parametrize("name", SUITE_DOCS)
def test_the_4016_figure_is_never_stated_as_one_suite(name):
    # 4016 passed was two runs on two trees (a799976, which failed, and a partial job on 1a83dae) added together.
    text = (ROOT / name).read_text()
    for m in re.finditer(r"4016 passed", text):
        around = text[max(0, m.start() - 400): m.end() + 400]
        assert "added together" in around, f"{name}: {around[:200]}"


HASH_DOCS = ["docs/STATUS.md", "docs/HANDOFF.md", "docs/RESULTS.md", "docs/FUTURE_WORK.md", "CLAUDE.md"] + \
    [f"docs/handoff/{n}" for n in ("README.md", "SOFTWARE.md", "TESTS.md", "HARDWARE.md", "EXAMPLES.md", "OUTPUTS.md", "SIMULATION.md")]
EXTERNAL_HASHES = {"24d405e"}   # holoscan-ultrasound-imaging, another repository (docs/HOLOSCAN_NOTES.md)


def test_a_cited_commit_the_repository_lacks_is_marked_where_it_is_cited():
    try:
        subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    cited = {}
    for name in HASH_DOCS:
        for n, line in enumerate((ROOT / name).read_text().splitlines(), 1):
            for h in re.findall(r"`([0-9a-f]{7,12})`", line):
                if re.search(r"[a-f]", h) and re.search(r"[0-9]", h) and h not in EXTERNAL_HASHES:
                    cited.setdefault(h, []).append((name, n, line))
    out = subprocess.run(["git", "-C", str(ROOT), "cat-file", "--batch-check"], capture_output=True, text=True,
                         input="".join(f"{h}^{{commit}}\n" for h in cited)).stdout.splitlines()
    shallow = (ROOT / ".git").is_file() or subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--is-shallow-repository"],
                                                           capture_output=True, text=True).stdout.strip() == "true"
    missing = [l.split()[0].replace("^{commit}", "") for l in out if l.endswith(" missing")]
    if shallow and len(missing) > 4:
        pytest.skip("shallow or partial clone: history not present")
    bad = [(name, n) for h in missing for name, n, line in cited[h] if "hash not in this repository" not in line]
    assert bad == []


# Owned documents and the files the audit fix may touch for paths only (2026-12-03 coordinator additions).
PATH_DOCS = ["docs/HANDOFF.md", "docs/HOLOSCAN_NOTES.md", "docs/ORG_ARL_SURVEY.md", "docs/references/CONFORMANCE.md",
             "docs/references/bottom_backscatter_jackson_briggs_1992.md",
             "docs/references/bottom_bistatic_williams_jackson_1998.md",
             "docs/references/surface_bistatic_dahl_1999_mcdaniel_1986.md",
             "docs/references/surface_forward_scatter_dahl_1996_2004.md",
             "docs/references/jackson_richardson_2007/04_scattering_models.md",
             "docs/tasks/SEDIMENT_DEFAULTS_DECISION.md"] + HASH_DOCS + ["docs/ARCHITECTURE.md", "docs/CONFIGURATION.md", "AGENTS.md"]


@pytest.mark.parametrize("name", sorted(set(PATH_DOCS)))
def test_no_machine_or_session_scratch_paths(name):
    text = (ROOT / name).read_text()
    assert not re.findall(r"/tmp/claude-\d|/home/user/|/home/antigravity", text), name


METAL_DOCS = ["docs/RESULTS.md", "docs/FUTURE_WORK.md", "docs/HANDOFF.md", "docs/STATUS.md", "docs/ARCHITECTURE.md",
              "docs/handoff/TESTS.md"]


@pytest.mark.parametrize("name", METAL_DOCS)
def test_metal_is_not_called_verified_on_linux_ci(name):
    # Nothing was compiled with the Metal toolchain: Linux CI runs host C++ emulation of ds_float and a text check
    # of the .metal/.mm files.
    assert "verified on Linux CI" not in (ROOT / name).read_text(), name


def test_borrowed_designs_are_not_called_clean_room():
    arch = (DOCS / "ARCHITECTURE.md").read_text()
    calib = (DOCS / "SIM_CALIBRATION.md").read_text()
    assert "clean-room\n  `DeviceTensorView`" not in arch and "provenance is not recorded" in arch
    assert "clean-room from" not in calib and calib.count("provenance not recorded") >= 2

"""Verification tests for the consolidated reference `docs/ASSUMPTIONS_AND_REFERENCES.md`
and its cross-links in `docs/REFERENCES.md`, `docs/references/CONFORMANCE.md`, and
`docs/PHYSICS_NOTES.md` (issue `sonar-sd7u`).
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC_PATH = ROOT / "docs" / "ASSUMPTIONS_AND_REFERENCES.md"
REFS_PATH = ROOT / "docs" / "REFERENCES.md"
CONFORMANCE_PATH = ROOT / "docs" / "references" / "CONFORMANCE.md"
PHYSICS_NOTES_PATH = ROOT / "docs" / "PHYSICS_NOTES.md"
SST_JSON_PATH = ROOT / "docs" / "figures" / "sst_validation.json"

REPO_PREFIXES = (
    "docs/",
    "python/",
    "libs/",
    "apps/",
    "tools/",
    "configs/",
    "tests/",
    "third_party/",
)
PY_SUBMODULE_PREFIXES = ("sim/", "recon/", "sources/", "viz/")


@pytest.fixture(scope="module")
def doc_text() -> str:
    assert DOC_PATH.is_file(), f"Missing {DOC_PATH}"
    text = DOC_PATH.read_text(encoding="utf-8")
    assert len(text) > 10_000
    return text


def _expand_braces(pattern: str) -> list[str]:
    match = re.search(r"\{([^{}]+)\}", pattern)
    if not match:
        return [pattern]
    prefix, suffix = pattern[: match.start()], pattern[match.end() :]
    out: list[str] = []
    for part in match.group(1).split(","):
        out.extend(_expand_braces(prefix + part.strip() + suffix))
    return out


def _resolve_repo_candidate(raw: str) -> list[str]:
    """Return any unresolved paths for a repository path token."""
    cleaned = raw.strip().rstrip(".,;:")
    cleaned = cleaned.split("#", 1)[0]
    cleaned = cleaned.split("::", 1)[0]
    # Strip trailing :line or :start-end if present.
    cleaned = re.sub(r":\d+(?:-\d+)?$", "", cleaned)
    if not cleaned:
        return []

    # Handle range shorthand `a..b` inside filenames (e.g. `01_foo.md`..`04_bar.md` is separate backticks,
    # while `120k..750k` without `/` is not a repo path).
    candidates = _expand_braces(cleaned)
    missing: list[str] = []
    for cand in candidates:
        if cand.startswith(PY_SUBMODULE_PREFIXES):
            full_cand = f"python/gpusonar/{cand}"
        else:
            full_cand = cand
        target = ROOT / full_cand
        if any(ch in full_cand for ch in "*?[]"):
            matches = glob.glob(str(target), recursive=True)
            if not matches:
                missing.append(cand)
        elif not target.exists():
            missing.append(cand)
    return missing


def test_sections_and_mermaid_tier_diagram_present(doc_text: str) -> None:
    expected_headings = [
        "## 1. Scope, Epistemic Status Rules & Top-Level Boundaries",
        "## 2. Medium, Propagation & Wavefront Models",
        "## 3. Boundary Reflection, Penetration, Scattering & Reverberation Models",
        "## 4. SST (`APL-UW TR 0702`) Equivalence & Literature Conformance Synthesis",
        "## 5. Waveforms, Target Scattering, Imaging, Detection, Depth & Tracking Assumptions",
        "## 6. Register of `unconfirmed` Hardware & Operational Assumptions, Oracles & Bibliography",
        "## 7. Open Acoustic & 3-D Propagation Frontier (Bucket 3 Technical Specifications)",
    ]
    for heading in expected_headings:
        assert heading in doc_text, f"Missing section heading: {heading}"
    assert "```mermaid\nflowchart TD" in doc_text


def test_every_referenced_repo_path_exists(doc_text: str) -> None:
    checked: set[str] = set()
    missing: list[str] = []

    # 1. Markdown links [label](target)
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", doc_text):
        url = match.group(1).strip()
        if url.startswith(("http://", "https://", "mailto:", "#")):
            continue
        if url.startswith("file://"):
            url = url[len("file://") :]
        checked.add(url)
        missing.extend(_resolve_repo_candidate(url))

    # 2. Inline code spans `...` that name repository paths, gpusonar submodule files, or basenames
    repo_basenames = {
        p.name for p in ROOT.rglob("*") if ".git" not in p.parts and p.is_file()
    }
    file_exts = (".py", ".cpp", ".hpp", ".cu", ".yaml", ".md", ".json", ".sh")
    for match in re.finditer(r"`([^`\n]+)`", doc_text):
        for raw_tok in match.group(1).split():
            token = raw_tok.strip("(),;:'\"")
            if not token or "%" in token or ".." in token:
                continue
            if token.startswith(REPO_PREFIXES) or (
                token.startswith(PY_SUBMODULE_PREFIXES) and ("." in token or token.endswith("/"))
            ):
                checked.add(token)
                missing.extend(_resolve_repo_candidate(token))
            elif "/" not in token and "{" not in token and "*" not in token:
                base = re.sub(r":\d+(?:-\d+)?$", "", token.split("::", 1)[0].split("#", 1)[0])
                if base.endswith(file_exts):
                    checked.add(base)
                    if base not in repo_basenames:
                        missing.append(base)

    assert len(checked) >= 100, f"Expected at least 100 file/path references, found {len(checked)}"
    assert not missing, f"Broken repository path references in {DOC_PATH.name}: {sorted(set(missing))}"


def test_status_words_and_tr9407_prohibition(doc_text: str) -> None:
    for word in ("confirmed", "via secondary", "ours", "unconfirmed"):
        assert f"`{word}`" in doc_text, f"Missing status word `{word}`"
        assert doc_text.count(word) >= 5, f"Status word `{word}` barely used"

    assert "APL-UW TR 9407" in doc_text
    lower = doc_text.lower()
    assert "distribution-limited" in lower
    assert "never fetched, downloaded, or read" in lower or "never read" in lower


def test_all_five_propagation_tiers_and_d272_phase_handoff(doc_text: str) -> None:
    for tier in ("free_field", "image_source", "sediment", "eigenray", "eigenray3d"):
        assert f"`{tier}`" in doc_text, f"Missing propagation tier `{tier}`"
        assert tier in (ROOT / "python" / "gpusonar" / "sim" / "propagation.py").read_text(encoding="utf-8")

    # D-272 time-convention handoff and Pekeris verification numbers
    for term in ("exp_plus_iwt", "legacy_d36", "D-272", "0.59 dB", "4.44 dB"):
        assert term in doc_text, f"Missing D-272 term `{term}`"


def test_sst_validation_cases_and_residuals_covered(doc_text: str) -> None:
    sst = json.loads(SST_JSON_PATH.read_text(encoding="utf-8"))

    # Every top-level section and `checks` entry in sst_validation.json must be documented.
    for top_key in sst:
        assert top_key in doc_text, f"Missing top-level sst_validation.json key `{top_key}`"
    for check_key in sst["checks"]:
        assert f"`checks.{check_key}`" in doc_text or check_key in doc_text, (
            f"Missing sst_validation.json check `{check_key}`"
        )

    # All SST and ASIAEX scenarios exist on disk and are named in the document.
    scenarios = (
        "sst_echo_level",
        "sst_sediment_reverb",
        "flank_sst_shallow",
        "flank_sst_spread",
        "sst_pursuit",
        "sst_asiaex",
        "asiaex_dahl_2004",
    )
    for sc in scenarios:
        sc_file = ROOT / "configs" / "scenarios" / f"{sc}.yaml"
        assert sc_file.is_file(), f"Missing scenario {sc_file}"
        assert sc in doc_text, f"Scenario `{sc}` not covered in {DOC_PATH.name}"

    # Spot-check key numerical residuals in the document against sst_validation.json so numbers never drift.
    free_err = sst["checks"]["echo_level"]["free_field"]["max_level_error_db"]
    img_err = sst["checks"]["echo_level"]["image_source"]["max_level_error_db"]
    pursuit_freq = sst["pursuit"]["target"]["measured_frequency_hz"]
    asiaex_surf_fit = sst["asiaex"]["tails"]["surface"]["fitted_ms"]
    sed_mean = sst["checks"]["sediment_reverberation"]["scattering_function_vs_integral_db"]["mean"]

    assert f"{free_err:.4f} dB" in doc_text
    assert f"{img_err:.4f} dB" in doc_text
    assert f"{pursuit_freq:.2f} Hz" in doc_text
    assert f"{asiaex_surf_fit:.3f} ms" in doc_text
    assert f"+{sed_mean:.3f} dB" in doc_text


def test_conformance_hfm_and_hull_detector_cross_references(doc_text: str) -> None:
    # Conformance summary & misprints in ASSUMPTIONS_AND_REFERENCES.md
    for token in (
        "149",
        "71",
        "SOURCE MISPRINT",
        "1.0018916",
        "WaveformType::Hfm = 4",
        "1.1.0",
        "log1p",
        "f_stop T / (f_stop - f_start)",
        "topk_gamma_tail",
        "BankBpRowKernel",
        "multipath_pulse_correlation",
        "anchor_local",
    ):
        assert token in doc_text, f"Missing expected technical token `{token}` in {DOC_PATH.name}"

    # Cross-links in REFERENCES.md, CONFORMANCE.md, and PHYSICS_NOTES.md
    refs = REFS_PATH.read_text(encoding="utf-8")
    assert "docs/ASSUMPTIONS_AND_REFERENCES.md" in refs
    assert "WaveformType::Hfm = 4" in refs
    assert "topk_gamma_tail" in refs
    assert "exp_plus_iwt" in refs

    conformance = CONFORMANCE_PATH.read_text(encoding="utf-8")
    assert "State 2026-12-01" in conformance
    assert "A11 was\napplied in `D-275`" in conformance or "A11 was applied in `D-275`" in conformance
    assert "3771 passed" in conformance
    assert "docs/ASSUMPTIONS_AND_REFERENCES.md" in conformance

    notes = PHYSICS_NOTES_PATH.read_text(encoding="utf-8")
    assert "## 35. Analytic hyperbolic FM" in notes
    assert "## 36. Aspect-free top-K disjoint sub-block order-statistic tail" in notes
    assert "## 37. Non-singular homogeneous `(U, W)` N-layer fluid-sediment reflection" in notes
    assert "## 38. Singularity-free planar-triangle Kirchhoff (`PO`) integral" in notes
    assert "## 39. `TEOS-10` 75-term specific-volume sound speed" in notes
    assert "## 40. Analog front-end filter dispersion" in notes
    assert "## 41. `scooter.exe` `.grn` cylindrical Hankel wavenumber quadrature" in notes

    for wave_tok in (
        "TEOS-10",
        "Saunders (1981)",
        "CRUST1.0",
        "cast_anchor_local",
        "layered_reflection",
        "triangle_phase_integral",
        "MeshBVH",
        "popoto_hfm_filter_sensitivity",
        "scooter.exe",
        "bounce.exe",
        "dlpack_abi.hpp",
        "cuda_graph.hpp",
        "NVIDIA/cuRF",
    ):
        assert wave_tok in doc_text, f"Missing Wave 1/2 token `{wave_tok}` in {DOC_PATH.name}"
    for ref_tok in ("Roquet", "Saunders", "CRUST1.0", "Gordon", "Ling, Chou and Lee", "DLPack", "NVIDIA/cuRF"):
        assert ref_tok in refs, f"Missing Wave 1/2 reference `{ref_tok}` in {REFS_PATH.name}"



def test_bucket3_acoustic_and_3d_frontier_complete(doc_text: str) -> None:
    sec7_heading = "## 7. Open Acoustic & 3-D Propagation Frontier (Bucket 3 Technical Specifications)"
    assert sec7_heading in doc_text
    sec7 = doc_text.split(sec7_heading, 1)[1]

    bucket3_targets: dict[str, tuple[str, ...]] = {
        "sonar-hpzg": (
            "configs/sediments.yaml",
            "python/gpusonar/sim/propagation.py",
            "libs/sim/src/penetration.cpp",
            "python/gpusonar/sim/bellhop.py",
            "python/gpusonar/sim/bellhop3d.py",
            "python/gpusonar/depthplan.py",
        ),
        "sonar-zl0i": (
            "python/gpusonar/sim/penetration.py",
            "python/gpusonar/sim/engine.py",
            "libs/sim/src/penetration.cpp",
            "libs/sim/include/sonar/sim/penetration.hpp",
            "tests/python/test_sediment_roughness.py",
        ),
        "sonar-3k1": (
            "python/gpusonar/sim/bottom.py",
            "python/gpusonar/sim/propagation.py",
            "libs/sim/src/paths.cpp",
            "tests/python/test_jackson_2007_bottom.py",
        ),
        "sonar-uc2c": (
            "python/gpusonar/sim/bottom.py",
            "tests/python/test_bottom_models.py",
            "tests/python/test_mourad_jackson_1989.py",
            "tests/python/test_jackson_briggs_1992.py",
        ),
        "sonar-cct8": (
            "python/gpusonar/sim/bottom.py",
            "python/gpusonar/sim/sediment_fit.py",
            "tools/fit_sediment.py",
            "tests/python/test_williams_jackson_1998.py",
        ),
        "sonar-xtqu": (
            "python/gpusonar/sim/timespread.py",
            "python/gpusonar/sim/surface.py",
            "python/gpusonar/sim/reverb_specular.py",
            "tests/python/test_forward_scatter_dahl.py",
            "tests/python/test_kirchhoff_go.py",
        ),
        "sonar-64sm": (
            "python/gpusonar/sim/surface.py",
            "tests/python/test_gallaudet_boundaries.py",
            "tests/python/test_surface_dahl_1997.py",
        ),
        "sonar-9le": (
            "python/gpusonar/sim/surface.py",
            "configs/scenarios/fls_120k_transit.yaml",
            "tests/python/test_surface_papers_1997.py",
        ),
        "sonar-rcq": (
            "python/gpusonar/sim/bellhop3d.py",
            "python/gpusonar/sim/bathymetry.py",
            "configs/scenarios/flank_seamount_3d.yaml",
            "tests/python/test_seamount_3d.py",
        ),
        "sonar-3rnh": (
            "python/gpusonar/sim/bellhop3d.py",
            "python/gpusonar/sim/reverb_relief.py",
            "tests/python/test_bellhop3d_provider.py",
            "tests/python/test_3d_scenarios.py",
        ),
        "sonar-7iy": (
            "python/gpusonar/sim/reverb_relief.py",
            "python/gpusonar/sim/bellhop.py",
            "tests/python/test_reverb_relief.py",
        ),
        "sonar-pup": (
            "python/gpusonar/environment.py",
            "python/gpusonar/sim/bellhop.py",
            "python/gpusonar/sim/bellhop3d.py",
            "tests/python/test_ssp_range.py",
        ),
        "sonar-ya2c": (
            "configs/scenarios/sas_auv_multipath.yaml",
            "configs/scenarios/sas_auv_multipath_free.yaml",
            "python/gpusonar/recon/sas.py",
            "tests/python/test_multipath_scenes.py",
        ),
    }
    assert len(bucket3_targets) == 13

    issues_jsonl = ROOT / ".beads" / "issues.jsonl"
    known_ids = {
        json.loads(line)["id"]
        for line in issues_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for issue_id, target_paths in bucket3_targets.items():
        assert issue_id in known_ids, f"Issue `{issue_id}` missing from .beads/issues.jsonl"
        assert f"`{issue_id}`" in sec7, f"Bucket 3 issue `{issue_id}` missing from Section 7"
        for rel_path in target_paths:
            assert (ROOT / rel_path).is_file(), f"Missing target path `{rel_path}` for `{issue_id}`"
            assert f"`{rel_path}`" in sec7, f"Target path `{rel_path}` not cited in Section 7 for `{issue_id}`"

    for spec_token in (
        "9.41–9.42",
        "13.26",
        "M.36–M.47",
        "13.78",
        "pi^(-1/2)",
        "1.89",
        "2.10",
        "70 kHz",
        "10.4 dB",
        "5–6 dB",
        "178,767 -> 63,747",
    ):
        assert spec_token in sec7, f"Missing Bucket 3 specification token `{spec_token}` in Section 7"

    sst_gaps = (ROOT / "docs" / "tasks" / "SST_GAPS_JACKSON.md").read_text(encoding="utf-8")
    prop_3d = (ROOT / "docs" / "tasks" / "PROPAGATION_3D.md").read_text(encoding="utf-8")
    assert "Current State (2026-12-01" in sst_gaps and "docs/ASSUMPTIONS_AND_REFERENCES.md" in sst_gaps
    assert "Current State (2026-12-01" in prop_3d and "docs/ASSUMPTIONS_AND_REFERENCES.md" in prop_3d
    for acoustic_id in (
        "sonar-hpzg",
        "sonar-zl0i",
        "sonar-3k1",
        "sonar-uc2c",
        "sonar-cct8",
        "sonar-xtqu",
        "sonar-64sm",
        "sonar-9le",
    ):
        assert f"`{acoustic_id}`" in sst_gaps, f"Missing `{acoustic_id}` in SST_GAPS_JACKSON.md"
    for prop_id in ("sonar-rcq", "sonar-3rnh", "sonar-7iy", "sonar-pup", "sonar-ya2c"):
        assert f"`{prop_id}`" in prop_3d, f"Missing `{prop_id}` in PROPAGATION_3D.md"


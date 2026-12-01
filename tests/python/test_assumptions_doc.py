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

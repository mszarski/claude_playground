"""`tools/software_diagrams.py` agrees with the C++/CUDA source tree, and `docs/handoff/SIMULATION.md`
lists and counts every scenario file under `configs/scenarios/` (`sonar-bbqr`)."""

import importlib.util
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("software_diagrams", ROOT / "tools" / "software_diagrams.py")
software_diagrams = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(software_diagrams)


def test_software_diagrams_check_passes_against_the_tree():
    assert software_diagrams.check() == []
    assert software_diagrams.main(["--check"]) == 0
    cu_on_disk = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "libs").rglob("*.cu"))
    cu_in_rows = sorted(cuda for *_, cuda, _ in software_diagrams.ROWS if cuda)
    assert cu_in_rows == cu_on_disk
    assert "libs/live/src/doppler_cuda.cu" in cu_in_rows
    assert len(cu_in_rows) == 12   # 10 before sonar-7n1z's mesh_cuda.cu and passive_cuda.cu


def _bands(arr, colour_hex: str) -> int:
    """How many separate horizontal bands of rows hold at least 40 pixels of this colour (one band per drawn box row)."""
    import numpy as np
    rgb = np.array([int(colour_hex[i:i + 2], 16) for i in (1, 3, 5)], dtype=float) / 255.0
    has = (np.linalg.norm(arr - rgb, axis=-1) < 0.06).sum(axis=1) > 40
    return int(np.sum(has[1:] & ~has[:-1])) + (1 if has[0] else 0)


def test_backends_head_diagram_is_drawn_and_current(tmp_path):
    """The committed docs/handoff/img/backends_head.png is what tools/software_diagrams.py draws from its ROWS today.

    Changed 2026-12-03 (audit item 4): the test compared the committed PNG's pixel size with a fresh drawing's within
    8 px both ways. Under `bbox_inches="tight"` the WIDTH follows the installed fonts' metrics (the longest text line
    sets it): 1439 px committed (drawn on the GPU job's image), 1420 px drawn on the CPU development machine (19 px, no
    row changed; the height is 929 px on both), so it failed on one machine and passed on the other. What it holds now,
    on any machine: the box rows counted in the image (aqua CUDA boxes, blue host boxes) equal those in a fresh drawing
    and those ROWS says; the heights agree within 8 px (one row is 53 px: 0.46 in at 115 dpi, so a row added or removed
    fails); the widths within 30 px (2 %; was 8). A label changed inside a box, or a longer note on a row, is not caught
    (the label was not before either)."""
    img = ROOT / "docs" / "handoff" / "img" / "backends_head.png"
    assert img.is_file() and img.stat().st_size > 20000
    software_md = (ROOT / "docs" / "handoff" / "SOFTWARE.md").read_text(encoding="utf-8")
    sec = software_md.split("### What has a CUDA build", 1)[1].split("### ", 1)[0]
    assert "twelve CUDA translation units" in sec
    assert "has no row in `tools/software_diagrams.py`" not in sec
    mpl_img = pytest.importorskip("matplotlib.image")

    def rgb(path):
        arr = mpl_img.imread(path)[..., :3]
        return arr / 255.0 if arr.max() > 1.5 else arr
    arr = rgb(img)
    out = tmp_path / "backends_head.png"
    software_diagrams.draw(out)
    arr_out = rgb(out)
    want_cuda = sum(1 for *_, cuda, _ in software_diagrams.ROWS if cuda)
    want_host = sum(1 for _, _, host, _, _ in software_diagrams.ROWS if host)
    assert want_cuda == 12   # 10 before sonar-7n1z
    for name, a in (("committed", arr), ("fresh", arr_out)):
        assert _bands(a, "#1baf7a") == want_cuda, f"{name} backends_head.png: aqua CUDA box rows != ROWS; run python3 tools/software_diagrams.py"
        assert _bands(a, "#2a78d6") == want_host, f"{name} backends_head.png: blue host box rows != ROWS; run python3 tools/software_diagrams.py"
    assert abs(arr.shape[0] - arr_out.shape[0]) <= 8 and abs(arr.shape[1] - arr_out.shape[1]) <= 30, (
        f"backends_head.png shape {arr.shape[:2]} != freshly drawn {arr_out.shape[:2]}; run python3 tools/software_diagrams.py"
    )


def test_simulation_handoff_scenario_catalogue_matches_configs():
    scenarios = sorted(p.stem for p in (ROOT / "configs" / "scenarios").glob("*.yaml"))
    assert len(scenarios) >= 102
    scenario_set = set(scenarios)

    text = (ROOT / "docs" / "handoff" / "SIMULATION.md").read_text(encoding="utf-8")
    sec = text.split("## 4. The scenario catalogue", 1)[1].split("### How a scenario file is written", 1)[0]

    # Stated total count in the catalogue introduction matches configs/scenarios/*.yaml.
    m_holds = re.search(r"`configs/scenarios/` holds \*\*(\d+) files\*\*", sec)
    assert m_holds is not None and int(m_holds.group(1)) == len(scenarios)
    m_lists = re.search(r"`docs/SCENARIOS\.md` lists all (\d+)\.", sec)
    assert m_lists is not None and int(m_lists.group(1)) == len(scenarios)

    parts = re.split(r"^### (.+)$", sec, flags=re.MULTILINE)
    assert len(parts) > 1
    heading_sum = 0
    seen = []
    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        body = parts[i + 1]
        counts = [int(n) for n in re.findall(r"\((\d+)\)", heading)]
        assert counts, f"heading lacks count: {heading!r}"
        want_count = sum(counts)
        heading_sum += want_count

        names = []
        for line in body.splitlines():
            if not line.startswith("| `"):
                continue
            cell = line.split("|")[1]
            tokens = re.findall(r"`([a-z0-9_]+)`", cell)
            assert tokens, line
            first = tokens[0]
            for tok in tokens:
                if tok.startswith("_"):
                    stem = first
                    while stem and f"{stem}{tok}" not in scenario_set and "_" in stem:
                        stem = stem.rsplit("_", 1)[0]
                    expanded = f"{stem}{tok}"
                    assert expanded in scenario_set, f"{heading}: shorthand {tok!r} after {first!r} -> {expanded!r} not in configs/scenarios"
                    names.append(expanded)
                else:
                    assert tok in scenario_set, f"{heading}: {tok!r} not in configs/scenarios"
                    names.append(tok)
        assert len(names) == want_count, f"{heading!r} states {want_count} scenarios, table lists {len(names)}: {names}"
        seen.extend(names)

    assert heading_sum == len(scenarios)
    assert len(seen) == len(set(seen)), f"duplicate scenario(s) in SIMULATION.md: {[s for s in seen if seen.count(s) > 1]}"
    assert sorted(seen) == scenarios

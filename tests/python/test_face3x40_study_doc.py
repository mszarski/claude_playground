"""docs/tasks/FACE_3X40_STUDY.md and the design report held to the committed JSONs of the 3 x 40 study (issue sonar-qr88; the owner,
2026-12-03: "leave both options documented and tested so we dont have to run again"). Nothing here simulates: the measured numbers
are read from docs/tasks/face3x40_deep12_eval*.json, written by tools/face3x40_study.py --measured from the GPU jobs' JSONs.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "docs" / "tasks"
sys.path.insert(0, str(ROOT / "tools"))

import face3x40_study as S  # noqa: E402

MEASURED = ["face3x40_deep12_eval.json", "face3x40_deep12_eval_job1.json"]


@pytest.mark.parametrize("name", MEASURED)
def test_a_measured_json_names_its_job_tree_seeds_and_every_variant(name):
    M = json.loads((TASKS / name).read_text())
    assert re.fullmatch(r"[0-9a-f]{24}", M["job"]) and re.fullmatch(r"[0-9a-f]{7,40}", M["tree"]), name
    assert M["pings_per_run"] == 6 and M["target_free_pings_per_run"] == 4 and M["seeds_planned"][0] == S.SCENE_SEED
    assert M["note"] and "projector" in M["note"]
    assert set(M["variants"]) == set(S.VARIANTS)               # every variant is either run or stated "not run", never estimated
    for k, v in M["variants"].items():
        assert v["status"] in ("run", "not run"), k
        if v["status"] == "run":
            assert v["seeds"] and all(t["pings"] == 6 * len(v["seeds"]) for t in v["targets"].values()), k
            assert v["background_pings"] == 4 * len(v["seeds"]), k
        else:
            assert {"variant": k, "build": v["build"], "case": v["case"], "seed": S.SCENE_SEED} in M["not_run"], k
    # the rows are what the summary is made of
    for k, v in M["variants"].items():
        if v["status"] != "run":
            continue
        for t, x in v["targets"].items():
            rows = [r for r in M["rows"] if r["variant"] == k and r["target"] == t]
            assert sum(r["detected"] for r in rows) == x["detected"], (k, t)


@pytest.mark.parametrize("name", MEASURED)
def test_the_control_reproduces_the_committed_baseline(name):
    """The 3 x 32 at the scene's seed gave the committed ss3_baseline of D-262 again: the same detected pings, margins within 0.2 dB.
    Narrowed 2026-12-03, said plainly: doppler_deep12_eval.json was run again with the projector at the bottom centre (D-321), while
    this control ran at [4, 0, 0] as D-262 did, so the control is checked against the D-262 figures it recorded (closing 1.2814 dB,
    every target 6 of 6), no longer against the file as it now stands (closing 1.1984 dB, crossing 5 of 6)."""
    M = json.loads((TASKS / name).read_text())
    c = M["control"]
    assert c["reproduced"] is True and "D-262" in c["against"]
    for t, p in c["targets"].items():
        assert p["committed_detected"] == p["detected"] == 6
        assert abs(p["margin_db"] - p["committed_margin_db"] - p["difference_db"]) < 1e-9 and abs(p["difference_db"]) <= 0.2
    assert c["targets"]["closing"]["committed_margin_db"] == pytest.approx(1.2813804581666668, abs=1e-9)


def test_the_study_document_carries_the_tables_the_jsons_give():
    doc = S.DOC.read_text()
    want = S.doc_tables(json.loads(S.STUDY_JSON.read_text()), json.loads(S.MEASURED_JSON.read_text()))
    assert want in doc, "regenerate with tools/face3x40_study.py --doc"
    head = doc.split(S.BEGIN)[0]
    assert head.index("## Results") < head.index("## What was done"), "results first"


def test_the_study_json_is_what_the_specs_give_now():
    """The engineering numbers and the free-field planner margins in docs/tasks/face3x40_study.json are what the build specs give
    today (the per-site plans are not recomputed here: they take minutes and Bellhop)."""
    St = json.loads(S.STUDY_JSON.read_text())
    for name in ("popoto_face_3x32", "popoto_face_3x40", "popoto_face_3x40_4ring"):
        now = json.loads(json.dumps(S.build_numbers(name, sites=False)))
        old = {k: v for k, v in St["builds"][name].items() if k != "planner_sites"}
        assert _close(now, old), name


def _close(a, b, path=""):
    """Equal structures, floats to 1e-9 relative."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        return all(_close(a[k], b[k], f"{path}.{k}") for k in a)
    if isinstance(a, list):
        assert len(a) == len(b), path
        return all(_close(x, y, path) for x, y in zip(a, b))
    if isinstance(a, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), path
        return True
    assert a == b, path
    return True


def test_the_design_report_names_the_3x40_family_as_an_alternate_and_keeps_the_default():
    design = (ROOT / "docs" / "DESIGN.md").read_text()
    assert "### Array alternate: the 3 x 40 face (3.6 m rows)" in design
    assert "| `popoto_face_3x32` (default) |" in design
    for n in ("popoto_face_3x40", "popoto_face_3x40_2ring", "popoto_face_3x40_4ring", "popoto_face_3x40_8k", "popoto_face_3x40_ss5"):
        assert f"| `{n}` |" in design, n
    import reference_plan
    assert reference_plan.REQUIREMENT_BUILD == "popoto_face_3x32"

"""The overview and handoff documents describe both face options as the committed sources say (sonar-p7e8, 2026-12-03).

D-320 (the Neptune T170 projector), D-321 (the projector at the bottom centre of the face) and D-322 (the 3 x 40 face as a
documented, tested alternate beside the default 3 x 32; the owner: "leave both options documented and tested so we dont have
to run again"). Held here, against the committed files and not against typed numbers:

- every overview / handoff document names both `popoto_face_3x32` and `popoto_face_3x40` and calls the 3 x 32 the default;
- the 3 x 40 numbers they quote (hits out of pings, hull margins, channels, boards, data rate) are those of
  `docs/tasks/face3x40_deep12_eval.json` and `docs/tasks/face3x40_study.json`;
- the direct-sound figure they quote is that of `docs/design/direct_sound_study.json`;
- no document calls the TR-1075D the current projector or `[4, 0, 0]` the current position without saying it is history;
- the physics-notes section range cited is the real last section of `docs/PHYSICS_NOTES.md`;
- the machine path removed from the open-data plan stays out.
Fast: reads JSON and Markdown only.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

OVERVIEW = ["README.md", "docs/ARCHITECTURE.md", "docs/POPOTO_PHYSICS_PRIMER.md", "docs/HYDROPHONE_LAYOUTS.md",
            "docs/SCENARIO_ATLAS.md", "docs/handoff/README.md", "docs/handoff/HARDWARE.md", "docs/handoff/SOFTWARE.md",
            "docs/handoff/SIMULATION.md", "docs/handoff/EXAMPLES.md", "docs/HANDOFF.md", "docs/FUTURE_WORK.md", "docs/STATUS.md"]
# The documents that carry the full statement of the two options (README's block, repeated where the brief puts it).
FULL = ["README.md", "docs/handoff/README.md", "docs/HANDOFF.md", "docs/FUTURE_WORK.md", "docs/handoff/SOFTWARE.md"]


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def study() -> dict:
    return json.loads((DOCS / "tasks" / "face3x40_study.json").read_text())


def measured() -> dict:
    return json.loads((DOCS / "tasks" / "face3x40_deep12_eval.json").read_text())


def hits(variant: str, target: str) -> str:
    t = measured()["variants"][variant]["targets"][target]
    return f"{t['detected']}/{t['pings']}"


def margin(variant: str, target: str) -> str:
    return f"{measured()['variants'][variant]['targets'][target]['margin_db']:+.2f}"


@pytest.mark.parametrize("name", OVERVIEW)
def test_each_overview_document_names_both_faces_and_the_default(name):
    t = text(name)
    assert "popoto_face_3x32" in t and "popoto_face_3x40" in t, name
    # "default" within a sentence's reach of the 3 x 32 build (either order).
    near = re.search(r"popoto_face_3x32[^\n]{0,200}default|default[^\n]{0,200}popoto_face_3x32", t)
    assert near, f"{name}: the 3 x 32 is not called the default"
    # ... and the 3 x 40 is never called the default.
    assert not re.search(r"popoto_face_3x40`? (?:is|stays|becomes) the default", t), name


@pytest.mark.parametrize("name", FULL)
def test_the_quoted_3x40_numbers_are_the_committed_ones(name):
    t = text(name)
    s = study()["builds"]
    b40, b32 = s["popoto_face_3x40"], s["popoto_face_3x32"]
    assert f"{b40['channels']} channels" in t and f"{b40['boards']} boards" in t
    assert f"{b40['rate_total_bit_s'] / 1e6:.1f} Mbit/s" in t and f"{b32['rate_total_bit_s'] / 1e6:.1f} Mbit/s" in t
    # One ring at 197 dB: the hulls not held; the 3 x 32 control; two and four rings; the 3 x 32 sea-state-5 alternate.
    assert f"closing {hits('3x40_1ring_197', 'closing')}, oblique {hits('3x40_1ring_197', 'oblique')} pings" in t
    assert f"the 3 x 32: {hits('3x32_1ring_197', 'closing')}, {hits('3x32_1ring_197', 'oblique')}" in t
    assert f"(hulls {margin('3x40_2ring_203', 'closing')} / {margin('3x40_2ring_203', 'oblique')} dB)" in t
    assert f"({margin('3x40_4ring_210', 'closing')} / {margin('3x40_4ring_210', 'oblique')} dB)" in t
    assert f"(closing {hits('3x32_ss5_4s_203', 'closing')}, oblique {hits('3x32_ss5_4s_203', 'oblique')})" in t


def test_the_five_seed_failures_named_in_the_documents_are_in_the_json():
    m = measured()["variants"]
    by_seed = lambda v, tgt: m[v]["targets"][tgt]["detected_by_seed"]    # noqa: E731
    # "fails at seed 62" for the 3 x 32 sea-state-5 alternate; "fails at seed 61" for the one-ring 3 x 40 (half of 6 pings).
    assert min(by_seed("3x32_ss5_4s_203", "oblique")["62"], by_seed("3x32_ss5_4s_203", "closing")["62"]) < 3
    assert by_seed("3x40_1ring_197", "oblique")["61"] < 3
    for name in ["README.md", "docs/STATUS.md", "docs/handoff/HARDWARE.md"]:
        assert "seed 62" in text(name), name


def test_the_direct_sound_figure_is_the_committed_one():
    d = json.loads((DOCS / "design" / "direct_sound_study.json").read_text())["popoto_long_range_3row"]
    assert d["projector_lever_arm"] == [0.0, 0.0, 1.0]
    over = f"+{d['summary']['overload_db_nearest']:.1f} dB"
    level = f"{max(h['direct_level_db_re_upa'] for h in d['hydrophones']):.1f} dB"
    near = f"{d['summary']['nearest_m']:.2f} m"
    assert (over, level, near) == ("+38.3 dB", "208.7 dB", "0.26 m")    # and the study JSON agrees:
    s = study()["builds"]["popoto_face_3x32"]["direct"]
    assert f"+{s['over_full_scale_db']:.1f} dB" == over and f"{s['level_db']:.1f} dB" == level
    for name in ["README.md", "docs/ARCHITECTURE.md", "docs/POPOTO_PHYSICS_PRIMER.md", "docs/STATUS.md", "docs/HANDOFF.md",
                 "docs/handoff/README.md", "docs/handoff/SIMULATION.md", "docs/FUTURE_WORK.md"]:
        t = text(name)
        assert over in t and level in t, name
    # The pre-D-321 figures are not stated as the current direct sound.
    assert "~192 dB" not in text("docs/POPOTO_PHYSICS_PRIMER.md")
    assert "+22 dB against full scale" not in text("docs/handoff/HARDWARE.md")


HISTORY = ("supersed", "history", "D-320", "former", "before 2026-12-03", "Before 2026-12-03")


@pytest.mark.parametrize("name", OVERVIEW + ["CLAUDE.md", "AGENTS.md"])
def test_no_document_calls_the_tr1075d_current_or_4_0_0_the_position(name):
    t = text(name)
    for m in re.finditer(r"TR-1075D", t):
        around = t[max(0, m.start() - 300): m.end() + 300]
        assert any(w in around for w in HISTORY), f"{name}: {t[max(0, m.start() - 120): m.end() + 60]!r}"
    for m in re.finditer(r"\[4(?:\.0)?, 0(?:\.0)?, 0(?:\.0)?\]", t):
        around = t[max(0, m.start() - 300): m.end() + 300]
        assert any(w in around for w in HISTORY + ("placeholder", "D-321", "before", "in that run")), \
            f"{name}: {t[max(0, m.start() - 120): m.end() + 60]!r}"


def test_the_shipped_face_builds_are_where_the_documents_put_them():
    import yaml
    for b in ("popoto_face_3x32", "popoto_face_3x32_ss5", "popoto_face_3x40", "popoto_face_3x40_2ring",
              "popoto_face_3x40_4ring", "popoto_face_3x40_8k", "popoto_face_3x40_ss5"):
        p = yaml.safe_load((ROOT / "configs" / "builds" / f"{b}.yaml").read_text())["projector"]
        assert [float(v) for v in p["position_m"]] == [0.0, 0.0, 1.0], b
        assert "Neptune T170" in p["model"], b
    assert "4 x Neptune T170" in yaml.safe_load((ROOT / "configs" / "builds" / "popoto_face_3x40_4ring.yaml").read_text())["projector"]["model"]


def test_the_physics_notes_range_cited_is_the_real_one():
    last = max(int(n) for n in re.findall(r"(?m)^## (\d+)\. ", text("docs/PHYSICS_NOTES.md")))
    for name in ["CLAUDE.md", "AGENTS.md", "docs/handoff/README.md", "README.md", "docs/STATUS.md", "docs/HANDOFF.md"]:
        cited = [int(n) for n in re.findall(r"Secs?\. 1 ?(?:–|-|to) ?(\d+)", text(name))]
        assert cited and all(n == last for n in cited), (name, cited, last)


def test_the_open_data_plan_names_no_machine_path():
    assert not re.findall(r"/home/antigravity|/home/user/|/tmp/claude-\d",
                          text("docs/tasks/OPEN_DATA_REAL_CALIBRATION_PLAN.md"))

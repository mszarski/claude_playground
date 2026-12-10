"""Apple Metal 3 + Accelerate backend (`Backend.Metal`) tests:
- runtime queries (`metal_compiled`, `metal_available`, `metal_device_count`, `metal_device_name`),
- 48-bit `ds_float` binary32 arrival-time and carrier-phase accuracy across 12 km Flank (`t = 16 s`),
  330 kHz SAS (`sas_minsas120`), and 5 MHz FLS (`l12_5d`),
- a text check (no shader compiler: the `.metal` files have never been compiled) of all `.metal` shaders and
  `.mm` pipeline entry points,
- Python `"metal"` / `"auto"` resolution, `sim/engine.py` `"cpp_metal"` reporting, and clean
  `RuntimeError` on builds without Metal (plus end-to-end GPU parity when `metal_available()` is True).
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import doppler, motion, pipeline
from gpusonar import _gpusonar as core
from gpusonar.recon import multigpu
from gpusonar.sim import engine as sim_engine

REPO_ROOT = Path(__file__).resolve().parents[2]


def _f32(x: float | np.floating) -> np.float32:
    return np.float32(x)


def _quick_two_sum(a: np.float32, b: np.float32) -> tuple[np.float32, np.float32]:
    s = np.float32(a + b)
    v = np.float32(s - a)
    e = np.float32(b - v)
    return s, e


def _two_sum(a: np.float32, b: np.float32) -> tuple[np.float32, np.float32]:
    s = np.float32(a + b)
    v = np.float32(s - a)
    e = np.float32(np.float32(a - np.float32(s - v)) + np.float32(b - v))
    return s, e


def _two_prod(a: np.float32, b: np.float32) -> tuple[np.float32, np.float32]:
    p = np.float32(a * b)
    # Exact IEEE-754 single-rounding FMA residual: float32(float64(a)*float64(b) - float64(p))
    e = np.float32(float(a) * float(b) - float(p))
    return p, e


def _ds_from_f64(d: float) -> tuple[np.float32, np.float32]:
    hi = np.float32(d)
    lo = np.float32(d - float(hi))
    return hi, lo


def _ds_to_f64(a: tuple[np.float32, np.float32]) -> float:
    return float(a[0]) + float(a[1])


def _ds_add(a: tuple[np.float32, np.float32], b: tuple[np.float32, np.float32]) -> tuple[np.float32, np.float32]:
    s = _two_sum(a[0], b[0])
    t = _two_sum(a[1], b[1])
    c = _quick_two_sum(s[0], np.float32(s[1] + t[0]))
    return _quick_two_sum(c[0], np.float32(c[1] + t[1]))


def _ds_sub(a: tuple[np.float32, np.float32], b: tuple[np.float32, np.float32]) -> tuple[np.float32, np.float32]:
    return _ds_add(a, (np.float32(-b[0]), np.float32(-b[1])))


def _ds_mul(a: tuple[np.float32, np.float32], b: tuple[np.float32, np.float32]) -> tuple[np.float32, np.float32]:
    p = _two_prod(a[0], b[0])
    cross = np.float32(float(a[1]) * float(b[0]) + float(np.float32(a[0] * b[1])))
    return _quick_two_sum(p[0], np.float32(p[1] + cross))


def _ds_div(a: tuple[np.float32, np.float32], b: tuple[np.float32, np.float32]) -> tuple[np.float32, np.float32]:
    q1 = np.float32(a[0] / b[0])
    r = _ds_sub(a, _ds_mul((q1, np.float32(0.0)), b))
    q2 = np.float32(r[0] / b[0])
    r = _ds_sub(r, _ds_mul((q2, np.float32(0.0)), b))
    q3 = np.float32(r[0] / b[0])
    return _ds_add(_quick_two_sum(q1, q2), (q3, np.float32(0.0)))


def _ds_sqrt(a: tuple[np.float32, np.float32]) -> tuple[np.float32, np.float32]:
    approx = np.float32(a[0] + a[1])
    if approx <= 0.0:
        return np.float32(0.0), np.float32(0.0)
    y = (np.float32(1.0 / math.sqrt(float(approx))), np.float32(0.0))
    for _ in range(2):
        y2 = _ds_mul(y, y)
        rem = _ds_sub((np.float32(1.0), np.float32(0.0)), _ds_mul(a, y2))
        y = _ds_add(y, _ds_mul(y, (np.float32(0.5 * rem[0]), np.float32(0.5 * rem[1]))))
    x = _ds_mul(a, y)
    res = _ds_sub(a, _ds_mul(x, x))
    return _ds_add(x, _ds_mul((np.float32(0.5 * y[0]), np.float32(0.5 * y[1])), res))


def _ds_frac_part_f32(v: np.float32) -> np.float32:
    return np.float32(v - np.trunc(v))


def _ds_frac_cycles(fc: tuple[np.float32, np.float32], tau: tuple[np.float32, np.float32]) -> float:
    p0 = _two_prod(fc[0], tau[0])
    p1 = _two_prod(fc[0], tau[1])
    p2 = _two_prod(fc[1], tau[0])
    p3 = _two_prod(fc[1], tau[1])
    s = _two_sum(_ds_frac_part_f32(p0[0]), _ds_frac_part_f32(p0[1]))
    s = _ds_add(s, _two_sum(_ds_frac_part_f32(p1[0]), _ds_frac_part_f32(p1[1])))
    s = _ds_add(s, _two_sum(_ds_frac_part_f32(p2[0]), _ds_frac_part_f32(p2[1])))
    s = _ds_add(s, _two_sum(_ds_frac_part_f32(p3[0]), _ds_frac_part_f32(p3[1])))
    val = _ds_to_f64(s)
    return val - math.floor(val)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def test_metal_runtime_queries_and_enum():
    assert hasattr(core.Backend, "Metal")
    assert core.Backend.Metal != core.Backend.Host
    assert core.Backend.Metal != core.Backend.Cuda
    compiled = core.metal_compiled()
    avail = core.metal_available()
    count = core.metal_device_count()
    name0 = core.metal_device_name(0)
    assert isinstance(compiled, bool)
    assert isinstance(avail, bool)
    assert isinstance(count, int)
    assert isinstance(name0, str)
    if sys.platform != "darwin" or not compiled:
        assert compiled is False
        assert avail is False
        assert count == 0
        assert name0 == ""
    elif avail:
        assert count >= 1
        assert len(name0) > 0


@pytest.mark.parametrize(
    "label,range_m,fc_hz",
    [
        ("flank_12km_16s", 12_000.0, 28.0e3),
        ("sas_minsas120_330kHz", 180.0, 330.0e3),
        ("fls_l12_5d_5MHz", 35.0, 5.0e6),
        ("stress_5MHz_at_16s", 12_000.0, 5.0e6),
    ],
)
def test_ds_float_arrival_and_phase_precision_across_sonar_regimes(label, range_m, fc_hz):
    c = 1497.25
    tx0 = np.array([125.0, -340.0, 22.5], dtype=np.float64)
    rx0 = np.array([126.4, -340.35, 22.7], dtype=np.float64)
    vel = np.array([2.8, -0.35, 0.04], dtype=np.float64)
    target = tx0 + np.array([0.8 * range_m, 0.6 * range_m, 18.0], dtype=np.float64)
    target_vel = np.array([-3.9, 1.4, 0.0], dtype=np.float64)
    u = 0.035

    # IEEE-754 double reference 4-pass arrival_time
    tx_u = tx0 + vel * u
    ts_ref = u
    for _ in range(4):
        r_out = np.linalg.norm((target + target_vel * ts_ref) - tx_u)
        ts_ref = u + r_out / c
    p_pos = target + target_vel * ts_ref
    t_ref = ts_ref
    for _ in range(4):
        r_back = np.linalg.norm(p_pos - (rx0 + vel * t_ref))
        t_ref = ts_ref + r_back / c

    # Binary32 ds_float 4-pass arrival_time
    c_ds = _ds_from_f64(c)
    u_ds = _ds_from_f64(u)
    tx_ds = [_ds_add(_ds_from_f64(tx0[k]), _ds_mul(_ds_from_f64(vel[k]), u_ds)) for k in range(3)]
    rx0_ds = [_ds_from_f64(rx0[k]) for k in range(3)]
    vel_ds = [_ds_from_f64(vel[k]) for k in range(3)]
    q_ds = [_ds_from_f64(target[k]) for k in range(3)]
    qv_ds = [_ds_from_f64(target_vel[k]) for k in range(3)]

    def ds_norm3(v):
        d2 = _ds_add(_ds_add(_ds_mul(v[0], v[0]), _ds_mul(v[1], v[1])), _ds_mul(v[2], v[2]))
        return _ds_sqrt(d2)

    ts_ds = u_ds
    for _ in range(4):
        diff = [_ds_sub(_ds_add(q_ds[k], _ds_mul(qv_ds[k], ts_ds)), tx_ds[k]) for k in range(3)]
        ts_ds = _ds_add(u_ds, _ds_div(ds_norm3(diff), c_ds))
    p_ds = [_ds_add(q_ds[k], _ds_mul(qv_ds[k], ts_ds)) for k in range(3)]
    t_ds = ts_ds
    for _ in range(4):
        rx_t = [_ds_add(rx0_ds[k], _ds_mul(vel_ds[k], t_ds)) for k in range(3)]
        diff = [_ds_sub(p_ds[k], rx_t[k]) for k in range(3)]
        t_ds = _ds_add(ts_ds, _ds_div(ds_norm3(diff), c_ds))

    tau_err_s = abs(_ds_to_f64(t_ds) - t_ref)
    assert tau_err_s < 0.5e-9, f"{label}: arrival error {tau_err_s:.3e} s >= 0.5 ns"

    cyc_ref = (fc_hz * t_ref) % 1.0
    cyc_got = _ds_frac_cycles(_ds_from_f64(fc_hz), t_ds)
    phase_err = abs(((cyc_got - cyc_ref + 0.5) % 1.0) - 0.5)
    assert phase_err < 1.0e-4, f"{label}: phase error {phase_err:.3e} cycles >= 1e-4"


def test_metal_shaders_text_check_and_mm_entry_point_parity():
    """A TEXT check, not a compile (no Metal compiler on Linux; the shaders have never been compiled): balanced
    delimiters, no `double`, atomics where needed, every `.mm` pipeline name defined as a kernel in its `.metal`."""
    shader_pairs = [
        ("libs/sim/src/synth_metal.metal", "libs/sim/src/synth_metal.mm", False),
        ("libs/sim/src/reverb_metal.metal", "libs/sim/src/reverb_metal.mm", True),
        ("libs/sim/src/conv_seabed_metal.metal", "libs/sim/src/conv_seabed_metal.mm", True),
        ("libs/dsp/src/pulse_compression_metal.metal", "libs/dsp/src/pulse_compression_metal.mm", False),
        ("libs/recon/src/backproject_metal.metal", "libs/recon/src/backproject_metal.mm", False),
        ("libs/detect/src/cfar_metal.metal", "libs/detect/src/cfar_metal.mm", False),
        ("libs/live/src/live_metal.metal", "libs/live/src/live_metal.mm", False),
        ("libs/sim/src/passive_metal.metal", "libs/sim/src/passive_metal.mm", False),   # sonar-jc0k
        ("libs/sim/src/mesh_metal.metal", "libs/sim/src/mesh_metal.mm", False),         # sonar-jc0k
    ]

    ds_header = (REPO_ROOT / "libs/core/include/sonar/core/ds_float.hpp").read_text(encoding="utf-8")
    assert "// BEGIN_SONAR_DS_HOST_ONLY" in ds_header
    ds_msl_part = _strip_comments(ds_header.split("// BEGIN_SONAR_DS_HOST_ONLY", 1)[0])
    assert re.search(r"\bdouble\b", ds_msl_part) is None

    kernel_re = re.compile(r"(?:\[\[kernel\]\]|\bkernel)\s+void\s+([A-Za-z0-9_]+)\s*\(")
    pso_re = re.compile(
        r'(?:metal_get_pipeline\s*\([^,]+,[^,]+,[^,]+,\s*"([A-Za-z0-9_]+)")|(?:live_pso\s*\([^,]+,\s*"([A-Za-z0-9_]+)")'
    )

    for metal_rel, mm_rel, need_atomic in shader_pairs:
        metal_path = REPO_ROOT / metal_rel
        mm_path = REPO_ROOT / mm_rel
        assert metal_path.is_file(), f"missing {metal_rel}"
        assert mm_path.is_file(), f"missing {mm_rel}"

        raw = metal_path.read_text(encoding="utf-8")
        assert len(raw) > 200
        assert '#include "sonar/core/ds_float.hpp"' in raw

        code = _strip_comments(raw)
        assert re.search(r"\bdouble\b", code) is None, f"raw double found in {metal_rel}"

        # Balanced braces, parens, and brackets
        for open_ch, close_ch in (("{", "}"), ("(", ")"), ("[", "]")):
            depth = 0
            for ch in code:
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                assert depth >= 0, f"unbalanced {close_ch!r} in {metal_rel}"
            assert depth == 0, f"unclosed {open_ch!r} in {metal_rel}"

        if need_atomic:
            assert "atomic_float" in code, f"{metal_rel} missing Metal 3 atomic_float"
            assert "atomic_fetch_add_explicit" in code, f"{metal_rel} missing atomic_fetch_add_explicit"

        if metal_rel == "libs/sim/src/synth_metal.metal":
            assert "atomic_float" not in code
            assert "atomic_fetch_add_explicit" not in code

        defined = set(kernel_re.findall(code))
        assert defined, f"no kernel entry points in {metal_rel}"

        mm_code = _strip_comments(mm_path.read_text(encoding="utf-8"))
        requested = {m[0] or m[1] for m in pso_re.findall(mm_code)}
        assert requested, f"no pipeline lookups in {mm_rel}"
        assert requested <= defined, f"{mm_rel} requests undefined kernels {requested - defined}"


_STRUCT_TYPES = {"int": "i32", "std::int32_t": "i32", "long": "i64", "std::int64_t": "i64", "float": "f32",
                 "ds_float": "ds", "ds_vec3": "ds3", "MetalSynthElement": "elem"}


def _struct_fields(text: str, name: str) -> list[tuple[str, str]]:
    """(field name, type) of `struct name { ... };` in declaration order, comments dropped; arrays as `type[size]`.
    One helper for every struct check in this file and in test_mills_cross.py. It was defined twice until 2026-12-04
    (sonar-l9cf): a names-only copy above a (name, type) copy, which shadowed it at import, so every caller already ran
    the (name, type) form; the names-only copy was removed and nothing a test compares changed."""
    body = re.search(r"struct\s+" + name + r"\s*\{(.*?)\};", _strip_comments(text), flags=re.DOTALL)
    assert body, f"struct {name} not found"
    fields = []
    for decl in body.group(1).split(";"):
        decl = " ".join(decl.split())
        if not decl:
            continue
        m = re.match(r"([A-Za-z_:][A-Za-z0-9_:]*)\s+(.+)$", decl)
        assert m, f"cannot read {decl!r} in {name}"
        kind = _STRUCT_TYPES.get(m.group(1), m.group(1))
        for var in m.group(2).split(","):
            var = var.strip()
            arr = re.match(r"([A-Za-z0-9_]+)\s*\[\s*([A-Za-z0-9_]+)\s*\]", var)
            if arr:
                size = {"kAbsorptionTableSize": "16", "kMaxEnvelopeBands": "33"}.get(arr.group(2), arr.group(2))
                fields.append((arr.group(1), f"{kind}[{size}]"))
            else:
                fields.append((var, kind))
    return fields


def test_no_test_module_defines_a_top_level_name_twice():
    """A second top-level `def` of one name shadows the first at import with no warning: `_struct_fields` was defined
    twice in this file until 2026-12-04 (sonar-l9cf), and a test function defined twice would never run. Held for
    every file under tests/python."""
    import ast
    import collections
    twice = {}
    for path in sorted((REPO_ROOT / "tests" / "python").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = collections.Counter(n.name for n in tree.body
                                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
        dup = sorted(k for k, v in names.items() if v > 1)
        if dup:
            twice[path.name] = dup
    assert twice == {}


def _type_of(code: str, name: str) -> list[str]:
    m = re.search(r"struct\s+" + name + r"\s*\{(.*?)\};", code, re.S)
    sizes = {"long": 8, "std::int64_t": 8, "int": 4, "std::int32_t": 4, "float": 4, "ds_float": 8, "DsBpGroup": 0}
    out = []
    for decl in m.group(1).split(";"):
        decl = decl.strip()
        if decl:
            t = decl.split()[0]
            out += [sizes.get(t, -1)] * (decl.count(",") + 1)
    return out


def test_metal_backproject_profile_correction_text():
    """sonar-cto5: the sound-speed profile correction in the Metal backprojection, as text (Metal is never compiled
    here): the kernel calls the double-single profile path the host tests run (ds_float.hpp), binds buffers 10-12 the
    dispatcher sets, widens both beam pre-tests by the table's angle margin, and the parameter structs the .mm fills
    have the .metal's fields in the same order with the same sizes (a layout mismatch would read garbage on the GPU,
    with no error)."""
    metal = _strip_comments((REPO_ROOT / "libs/recon/src/backproject_metal.metal").read_text(encoding="utf-8"))
    mm = _strip_comments((REPO_ROOT / "libs/recon/src/backproject_metal.mm").read_text(encoding="utf-8"))
    ds = _strip_comments((REPO_ROOT / "libs/core/include/sonar/core/ds_float.hpp").read_text(encoding="utf-8"))
    ds_msl = ds.split("BEGIN_SONAR_DS_HOST_ONLY", 1)[0]
    for fn in ("ds_reference_delay_profile_core", "ds_profile_time_core", "ds_apparent_vector", "ds_profile_speed",
               "ds_element_delay_f", "ds_element_split"):
        assert re.search(r"SONAR_DS_INLINE\s+\w+\s+" + fn + r"\s*\(", ds_msl), fn   # in the part Metal compiles
    assert "ds_reference_delay_profile_core(" in metal and "ds_element_delay_f(" in metal
    assert "ds_element_split(" in metal
    for i, what in ((10, "DsProfileHeader"), (11, "prof_excess"), (12, "prof_dsin")):
        assert re.search(what + r"[^,]*\[\[buffer\(" + str(i) + r"\)\]\]", metal), i
        assert f"atIndex:{i}]" in mm, i
    assert "p.angle_margin" in metal and "p.extra_margin" in metal
    assert "not in the Metal kernel" not in (REPO_ROOT / "libs/recon/src/backproject.cpp").read_text(encoding="utf-8")
    for struct in ("MetalBpGroup", "MetalBpRecord", "MetalCullParams", "MetalBpKernelParams"):
        assert _struct_fields(metal, struct) == _struct_fields(mm, struct), struct
        assert _type_of(metal, struct) == _type_of(mm, struct), struct
        assert -1 not in _type_of(metal, struct), struct


def test_python_backend_selection_and_engine_labels(monkeypatch):
    assert sim_engine.on_backend(core.Backend.Host) == "cpp_host"
    assert sim_engine.on_backend(core.Backend.Cuda) == "cpp_cuda"
    assert sim_engine.on_backend(core.Backend.Metal) == "cpp_metal"

    assert doppler.batched({"batched": "auto"}, core.Backend.Metal) is True
    assert doppler.batched({"batched": "auto"}, "metal") is True
    assert doppler.batched({"batched": "off"}, core.Backend.Metal) is False
    assert "metal" in motion.DELAY_BACKENDS

    # Verify exact Cuda -> Metal -> Host auto priority order via monkeypatch.
    monkeypatch.setattr(core, "cuda_available", lambda: True)
    monkeypatch.setattr(core, "metal_available", lambda: True)
    assert pipeline.resolve_backend("auto") == core.Backend.Cuda
    assert motion._delay_backend(motion.MotionOptions(delay_backend="auto")) == core.Backend.Cuda

    monkeypatch.setattr(core, "cuda_available", lambda: False)
    monkeypatch.setattr(core, "metal_available", lambda: True)
    assert pipeline.resolve_backend("auto") == core.Backend.Metal
    assert pipeline.resolve_backend("metal") == core.Backend.Metal
    assert motion._delay_backend(motion.MotionOptions(delay_backend="auto")) == core.Backend.Metal
    assert motion._delay_backend(motion.MotionOptions(delay_backend="metal")) == core.Backend.Metal

    monkeypatch.setattr(core, "cuda_available", lambda: False)
    monkeypatch.setattr(core, "metal_available", lambda: False)
    assert pipeline.resolve_backend("auto") == core.Backend.Host
    assert motion._delay_backend(motion.MotionOptions(delay_backend="auto")) == core.Backend.Host


def test_metal_backend_error_on_unavailable_or_end_to_end_on_macos():
    rec = gs.PingRecord()
    rec.environment.sound_speed = 1500.0
    rec.transmit.waveform.type = gs.WaveformType.Lfm
    rec.transmit.waveform.f_start = 20_000.0
    rec.transmit.waveform.f_stop = 30_000.0
    rec.transmit.waveform.duration = 0.002
    rec.transmit.waveform.amplitude = 1.0
    rx0 = core.Element()
    rx0.lever_arm = (0.0, 0.0, 0.0)
    rx1 = core.Element()
    rx1.lever_arm = (0.0, 0.03, 0.0)
    rec.geometry.rx = [rx0, rx1]
    rec.samples.sample_rate = 100_000.0
    rec.samples.start_time = 0.005
    rec.samples.array = np.zeros((2, 512), dtype=np.float32)
    rec.set_default_channel_tables()

    if not core.metal_available():
        with pytest.raises(RuntimeError, match="no Metal device is usable"):
            pipeline.resolve_backend("metal")
        with pytest.raises(RuntimeError, match="Metal"):
            motion._delay_backend(motion.MotionOptions(delay_backend="metal"))

        pwr = np.ones((4, 32), dtype=np.float32)
        with pytest.raises(RuntimeError, match="SONAR_HAVE_METAL=OFF|Metal"):
            core.cfar(pwr, pfa=1e-4, guard=2, train=8, backend=core.Backend.Metal)

        with pytest.raises(RuntimeError, match="SONAR_HAVE_METAL=OFF|Metal"):
            core.to_baseband(rec.copy(), backend=core.Backend.Metal)
        bb = rec.copy()
        core.to_baseband(bb, backend=core.Backend.Host)
        with pytest.raises(RuntimeError, match="SONAR_HAVE_METAL=OFF|Metal"):
            core.pulse_compress(bb.copy(), backend=core.Backend.Metal)
        core.pulse_compress(bb, backend=core.Backend.Host)
        pts = np.array([[10.0, 0.0, 0.0], [12.0, 1.0, 0.0]], dtype=np.float64)
        with pytest.raises(RuntimeError, match="SONAR_HAVE_METAL=OFF|Metal"):
            core.backproject([bb], pts, backend=core.Backend.Metal)
        grid = pts.reshape(1, 2, 3)
        with pytest.raises(RuntimeError, match="SONAR_HAVE_METAL=OFF|Metal"):
            multigpu.backproject_tiles([bb], grid, backend="metal")
        from gpusonar.live import LiveChain
        for eng in ("python", "cpp"):
            with pytest.raises(RuntimeError, match="backend.*metal.*no Metal device"):
                LiveChain({"engine": eng, "backend": "metal"})
        import json as _json
        assert _json.loads(core.live_options_from_text("backend=metal"))["backend"] == "metal"
        return

    # On Apple Silicon macOS with an active Metal GPU, verify end-to-end parity against Host!
    from gpusonar.sim import run_scenario
    sim_rec = run_scenario("stripmap_points", backend=core.Backend.Host).records[0]
    sim_metal = run_scenario("stripmap_points", backend=core.Backend.Metal).records[0]
    assert '"cpp_metal"' in sim_metal.metadata.extra_json
    np.testing.assert_allclose(sim_metal.samples.array, sim_rec.samples.array, rtol=1e-4, atol=1e-4)

    bb_h, bb_m = sim_rec.copy(), sim_metal.copy()
    core.to_baseband(bb_h, backend=core.Backend.Host)
    core.to_baseband(bb_m, backend=core.Backend.Metal)
    core.pulse_compress(bb_h, backend=core.Backend.Host)
    core.pulse_compress(bb_m, backend=core.Backend.Metal)
    np.testing.assert_allclose(bb_m.samples.array, bb_h.samples.array, rtol=1e-4, atol=1e-4)

    pts = np.array([[40.0, 14.0, 0.0], [40.0, 15.0, 0.0], [41.0, 14.0, 0.0], [41.0, 15.0, 0.0]], dtype=np.float64)
    img_h = multigpu.backproject_tiles([bb_h], pts.reshape(2, 2, 3), backend="host")
    img_m = multigpu.backproject_tiles([bb_m], pts.reshape(2, 2, 3), backend="metal")
    np.testing.assert_allclose(img_m, img_h, rtol=1e-4, atol=1e-4)


# --- the HFM re-seed interval on Metal (sonar-td8u) -----------------------------------------------------------------
# The Metal synthesis kernel has never been compiled or run (no Apple hardware here, docs/METAL.md). What can be held on
# Linux: the host-side struct and the shader's struct carry the same fields in the same order (the buffer is copied
# byte for byte), the shader reads the interval where it steps an HFM phase, the .mm fills it, and the shader's float32
# stepping is emulated here in NumPy float32 (as the ds_float checks above emulate its double-single arithmetic).

def test_metal_synth_params_struct_matches_the_host_copy_field_for_field():
    metal = (REPO_ROOT / "libs/sim/src/synth_metal.metal").read_text(encoding="utf-8")
    mm = (REPO_ROOT / "libs/sim/src/synth_metal.mm").read_text(encoding="utf-8")
    for name in ("MetalSynthParams", "MetalSynthElement", "MetalSynthPath"):
        assert _struct_fields(metal, name) == _struct_fields(mm, name), name
    assert ("hfm_reseed_interval", "i32") in _struct_fields(metal, "MetalSynthParams")


def test_metal_synth_kernel_reads_the_hfm_reseed_interval():
    metal = _strip_comments((REPO_ROOT / "libs/sim/src/synth_metal.metal").read_text(encoding="utf-8"))
    mm = _strip_comments((REPO_ROOT / "libs/sim/src/synth_metal.mm").read_text(encoding="utf-8"))
    assert re.search(r"block\s*=\s*params\.waveform_type\s*==\s*4\s*\?\s*long\(params\.hfm_reseed_interval\)\s*:\s*16", metal)
    assert re.search(r"mp\.hfm_reseed_interval\s*=\s*params\.hfm_reseed_interval", mm)


def _metal_stepped_phasors(cycles: np.ndarray, block: int) -> np.ndarray:
    """synth_pairs_kernel's phasor in float32: c0, c1 - c0 and c2 - 2 c1 + c0 to float (the kernel forms them in
    double-single; here in float64 and rounded once), cos and sin in float32, the recurrence in float32."""
    two_pi = np.float32(6.283185307)
    out = np.empty(len(cycles), dtype=np.complex128)
    for n0 in range(0, len(cycles) - 2, block):
        c0, c1, c2 = cycles[n0], cycles[n0 + 1], cycles[n0 + 2]
        phi0, dc1, dc2 = np.float32(c0 % 1.0), np.float32(c1 - c0), np.float32(c2 - 2.0 * c1 + c0)
        z = [np.float32(np.cos(np.float32(two_pi * phi0))), np.float32(np.sin(np.float32(two_pi * phi0)))]
        r = [np.float32(np.cos(np.float32(two_pi * dc1))), np.float32(np.sin(np.float32(two_pi * dc1)))]
        q = [np.float32(np.cos(np.float32(two_pi * dc2))), np.float32(np.sin(np.float32(two_pi * dc2)))]
        for n in range(n0, min(n0 + block, len(cycles))):
            out[n] = complex(z[0], z[1])
            z = [np.float32(z[0] * r[0] - z[1] * r[1]), np.float32(z[0] * r[1] + z[1] * r[0])]
            r = [np.float32(r[0] * q[0] - r[1] * q[1]), np.float32(r[0] * q[1] + r[1] * q[0])]
    return out


@pytest.mark.parametrize("fs", [8000.0, 102400.0])
def test_metal_float32_hfm_stepping_error_at_each_interval(fs):
    """The 12 km sweep (4-6 kHz, 2 s; baseband at 8 kHz less the mixer, and real at the boards' 102.4 kHz): the float32
    stepping's largest error against the exact phasor is under the third-derivative bound of the interval plus the
    float32 terms of the recurrence (phi0, c1 - c0 rounded to float32: up to 2^-24 of a cycle each, carried k steps;
    the product rounding of z and r, a few 2^-24 a step). Interval 16 on Metal: float32 rounding is of the same order as
    the stepping itself. Ours; emulation, not the shader."""
    f0, f1, dur = 4000.0, 6000.0, 2.0
    k = (1.0 / f1 - 1.0 / f0) / dur
    n = np.arange(int(0.25 * fs))                         # the top quarter of the sweep: the third derivative is largest there
    u = (dur - 0.25) + n / fs
    cyc = np.log1p(k * f0 * u) / k
    if fs == 8000.0:
        cyc = cyc - 5000.0 * n / fs                       # baseband: less the mixer (linear in n)
    exact = np.exp(2j * np.pi * (cyc % 1.0))
    phi3 = 2.0 * k * k * f1 ** 3 / fs ** 3
    worst = {}
    for block in (4, 8, 16):
        err = float(np.max(np.abs(_metal_stepped_phasors(cyc, block) - exact)))
        step = 2.0 * math.pi * phi3 * (block - 1) * (block - 2) * (block - 3) / 6.0
        rounding = 2.0 * math.pi * 2.0 ** -24 * (1.0 + 0.5 * (block - 1) * block) + 4.0 * block * 2.0 ** -24
        assert err <= step + rounding, f"fs {fs}, interval {block}: {err:.3e} > {step:.3e} + {rounding:.3e}"
        worst[block] = err
    assert worst[16] >= worst[4]


_ALL_METAL_PAIRS = [
    ("libs/sim/src/synth_metal.metal", "libs/sim/src/synth_metal.mm"),
    ("libs/sim/src/reverb_metal.metal", "libs/sim/src/reverb_metal.mm"),
    ("libs/sim/src/conv_seabed_metal.metal", "libs/sim/src/conv_seabed_metal.mm"),
    ("libs/dsp/src/pulse_compression_metal.metal", "libs/dsp/src/pulse_compression_metal.mm"),
    ("libs/recon/src/backproject_metal.metal", "libs/recon/src/backproject_metal.mm"),
    ("libs/detect/src/cfar_metal.metal", "libs/detect/src/cfar_metal.mm"),
    ("libs/live/src/live_metal.metal", "libs/live/src/live_metal.mm"),
    ("libs/sim/src/passive_metal.metal", "libs/sim/src/passive_metal.mm"),
    ("libs/sim/src/mesh_metal.metal", "libs/sim/src/mesh_metal.mm"),
]

# sonar-jc0k: shaders whose structs and arithmetic live in one header shared with the host emulation (no second copy
# of a struct in the .mm to compare field for field; the .mm static_asserts the size instead).
_SHARED_HEADER_SHADERS = {
    "libs/sim/src/passive_metal.metal": "libs/sim/include/sonar/sim/passive_float.hpp",
    "libs/sim/src/mesh_metal.metal": "libs/sim/include/sonar/sim/mesh_float.hpp",
}

_CANONICAL_STRUCT_TYPES = {
    "int": "i32",
    "std::int32_t": "i32",
    "sonar_ds_int32": "i32",
    "uint": "u32",
    "std::uint32_t": "u32",
    "long": "i64",
    "std::int64_t": "i64",
    "sonar_ds_int64": "i64",
    "ulong": "u64",
    "std::uint64_t": "u64",
    "uchar": "u8",
    "unsigned char": "u8",
    "std::uint8_t": "u8",
    "float": "f32",
    "ds_float": "ds",
    "ds_vec3": "ds3",
    "ds_mat3": "ds3x3",
    "DsBpGroup": "DsBpGroup",
    "MetalSynthElement": "MetalSynthElement",
}

_MOCK_METAL_STDLIB = r"""
#pragma once
#include <cmath>
#include <cstdint>

#define device
#define constant const
#define threadgroup
#define thread
#define kernel

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = unsigned long;

struct float2 { float x; float y; };
struct float3 { float x; float y; float z; };
struct float4 { float x; float y; float z; float w; };
struct uint2 { uint x; uint y; };
struct uint3 { uint x; uint y; uint z; };

namespace metal {
using ::uchar;
using ::ushort;
using ::uint;
using ::ulong;
using ::float2;
using ::float3;
using ::float4;
using ::uint2;
using ::uint3;

enum memory_order { memory_order_relaxed = 0 };
namespace mem_flags {
  enum mem_flag { mem_none = 0, mem_device = 1, mem_threadgroup = 2 };
}
using mem_flags::mem_none;
using mem_flags::mem_device;
using mem_flags::mem_threadgroup;

struct atomic_float { float _v; };
struct atomic_uint { uint _v; };
struct atomic_int { int _v; };

inline float atomic_fetch_add_explicit(volatile atomic_float* p, float v, memory_order) { return p->_v + v; }
inline float atomic_fetch_add_explicit(atomic_float* p, float v, memory_order) { return p->_v + v; }
inline uint atomic_fetch_add_explicit(atomic_uint* p, uint v, memory_order) { return p->_v + v; }
inline int atomic_fetch_add_explicit(atomic_int* p, int v, memory_order) { return p->_v + v; }
inline int atomic_fetch_max_explicit(atomic_int* p, int v, memory_order) { return p->_v > v ? p->_v : v; }
inline uint atomic_fetch_max_explicit(atomic_uint* p, uint v, memory_order) { return p->_v > v ? p->_v : v; }
inline void atomic_store_explicit(atomic_float* p, float v, memory_order) { p->_v = v; }
inline float atomic_load_explicit(const atomic_float* p, memory_order) { return p->_v; }
inline void threadgroup_barrier(mem_flags::mem_flag) {}
template <typename T, typename U> inline T as_type(U v) { T t; __builtin_memcpy(&t, &v, sizeof(T)); return t; }

inline float fma(float a, float b, float c) { return std::fma(a, b, c); }
inline float sqrt(float a) { return std::sqrt(a); }
inline float rsqrt(float a) { return 1.0f / std::sqrt(a); }
inline float floor(float a) { return std::floor(a); }
inline float ceil(float a) { return std::ceil(a); }
inline float trunc(float a) { return std::trunc(a); }
inline float rint(float a) { return std::rint(a); }
inline float round(float a) { return std::round(a); }
inline float fabs(float a) { return std::fabs(a); }
inline float abs(float a) { return std::fabs(a); }
inline int abs(int a) { return a < 0 ? -a : a; }
inline long abs(long a) { return a < 0 ? -a : a; }
inline float sin(float a) { return std::sin(a); }
inline float cos(float a) { return std::cos(a); }
inline float asin(float a) { return std::asin(a); }
inline float acos(float a) { return std::acos(a); }
inline float atan2(float y, float x) { return std::atan2(y, x); }
inline float exp(float a) { return std::exp(a); }
inline float log(float a) { return std::log(a); }
inline float log10(float a) { return std::log10(a); }
inline float pow(float a, float b) { return std::pow(a, b); }
inline float ldexp(float a, int e) { return std::ldexp(a, e); }
inline bool isfinite(float a) { return std::isfinite(a); }
inline bool isnan(float a) { return std::isnan(a); }
// sonar-jc0k: the explicit precise variants (MSL Specification 4.1 section 6.6, "metal::precise and metal::fast nested
// namespaces"), used by ds_float.hpp's ds_sin_f / ds_cos_f / ds_exp_f.
namespace precise {
inline float sin(float a) { return std::sin(a); }
inline float cos(float a) { return std::cos(a); }
inline float exp(float a) { return std::exp(a); }
}  // namespace precise

template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }
template <typename T> inline T clamp(T x, T lo, T hi) { return min(max(x, lo), hi); }
}  // namespace metal
"""


def _parse_all_structs(code: str) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for m in re.finditer(r"\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^{}]*)\};", _strip_comments(code), flags=re.DOTALL):
        name = m.group(1)
        fields: list[tuple[str, str]] = []
        for decl in m.group(2).split(";"):
            decl = " ".join(decl.split())
            if not decl:
                continue
            dm = re.match(r"((?:unsigned\s+char)|[A-Za-z_:][A-Za-z0-9_:]*)\s+(.+)$", decl)
            assert dm, f"cannot parse {decl!r} in {name}"
            kind = _CANONICAL_STRUCT_TYPES.get(dm.group(1), dm.group(1))
            for var in dm.group(2).split(","):
                var = var.strip()
                arr = re.match(r"([A-Za-z0-9_]+)\s*((?:\[\s*[A-Za-z0-9_]+\s*\])+)$", var)
                if arr:
                    dims = re.findall(r"\[\s*([A-Za-z0-9_]+)\s*\]", arr.group(2))
                    norm_dims = [
                        {"kAbsorptionTableSize": "16", "kMaxEnvelopeBands": "33", "SONAR_DS_MAX_PROFILE_KNOTS": "64"}.get(d, d)
                        for d in dims
                    ]
                    fields.append((arr.group(1), kind + "".join(f"[{d}]" for d in norm_dims)))
                else:
                    fields.append((var, kind))
        out[name] = fields
    return out


def test_metal_all_shared_structs_address_spaces_and_constant_offsets():
    """sonar-8t4c: across all 6 `.metal`/`.mm` pairs and the MSL half of `ds_float.hpp`:
    1) all 53 shared structs match field-for-field and canonical type-for-type,
    2) every pointer (`*`) and reference (`&`) parameter in `ds_float.hpp` (MSL section) and all 6 `.metal` shaders
       carries an explicit MSL address-space qualifier (`device`, `constant`, `thread`, `threadgroup`, or `SONAR_DS_ADDRESS_*`),
    3) `SONAR_DS_ADDRESS_CONST` is reserved for `DsProfileHeader&` (bound as a `constant` buffer at offset 0), while
       `DsBpGroup&` uses `SONAR_DS_ADDRESS_THREAD_CONST` (`thread const` on Metal) and `ds_mat3` is passed by value,
    4) no Objective-C++ `setBuffer:offset:atIndex:` call binds a non-zero dynamic byte offset to a `constant` buffer."""
    total_structs = 0
    for metal_rel, mm_rel in _ALL_METAL_PAIRS:
        ms = _parse_all_structs((REPO_ROOT / metal_rel).read_text(encoding="utf-8"))
        mms = _parse_all_structs((REPO_ROOT / mm_rel).read_text(encoding="utf-8"))
        shared = sorted(set(ms) & set(mms))
        if metal_rel in _SHARED_HEADER_SHADERS:
            assert not shared, f"{metal_rel}: a struct copied into {mm_rel}; the shared header holds the one copy"
            continue
        assert shared, f"no shared structs in {metal_rel}"
        for s in shared:
            assert ms[s] == mms[s], f"{s} layout mismatch between {metal_rel} and {mm_rel}"
            total_structs += 1
    assert total_structs >= 53

    addr_re = re.compile(
        r"\b(?:device|constant|thread|threadgroup|SONAR_DS_ADDRESS_CONST|SONAR_DS_ADDRESS_DEVICE|"
        r"SONAR_DS_ADDRESS_DEVICE_IN|SONAR_DS_ADDRESS_THREAD|SONAR_DS_ADDRESS_THREAD_CONST)\b"
    )
    fn_re = re.compile(
        r"(?:SONAR_DS_INLINE|inline|static\s+inline|kernel)\s+[A-Za-z0-9_:<>]+\s+([A-Za-z0-9_]+)\s*\(([^)]*)\)\s*\{"
    )

    ds_raw = (REPO_ROOT / "libs/core/include/sonar/core/ds_float.hpp").read_text(encoding="utf-8")
    ds_msl = _strip_comments(ds_raw.split("// BEGIN_SONAR_DS_HOST_ONLY", 1)[0])
    # SONAR_DS_ADDRESS_CONST must only appear on DsProfileHeader& (true constant buffer), never on DsBpGroup& or ds_mat3&.
    for m in re.finditer(r"SONAR_DS_ADDRESS_CONST\s+([A-Za-z0-9_]+)\s*&", ds_msl):
        assert m.group(1) == "DsProfileHeader", f"SONAR_DS_ADDRESS_CONST used on non-constant-buffer type {m.group(1)}"

    checked_params = 0
    sources = [("libs/core/include/sonar/core/ds_float.hpp", ds_msl)] + [
        (h, _strip_comments((REPO_ROOT / h).read_text(encoding="utf-8").split("// BEGIN_SONAR_DS_HOST_ONLY", 1)[0]))
        for h in sorted(set(_SHARED_HEADER_SHADERS.values()) | {"libs/sim/include/sonar/sim/conv_fft_float.hpp"})
    ] + [
        (m_rel, _strip_comments((REPO_ROOT / m_rel).read_text(encoding="utf-8"))) for m_rel, _ in _ALL_METAL_PAIRS
    ]
    for rel, code in sources:
        code_no_attr = re.sub(r"\[\[[A-Za-z0-9_]+(?:\([^)]*\))?\]\]", "", code)
        for fm in fn_re.finditer(code_no_attr):
            fn_name = fm.group(1)
            for param in [p.strip() for p in fm.group(2).split(",") if p.strip()]:
                if "*" in param or "&" in param:
                    checked_params += 1
                    assert addr_re.search(param), f"unqualified pointer/ref param in {rel}::{fn_name}: {param!r}"
    assert checked_params >= 290

    kernel_re = re.compile(r"\bkernel\s+void\s+([A-Za-z0-9_]+)\s*\(([^)]*)\)", flags=re.DOTALL)
    buf_param_re = re.compile(r"\b(constant|device)\b[^,]*\[\[buffer\((\d+)\)\]\]")
    checked_bindings = 0
    for metal_rel, mm_rel in _ALL_METAL_PAIRS:
        mcode = _strip_comments((REPO_ROOT / metal_rel).read_text(encoding="utf-8"))
        mmcode = _strip_comments((REPO_ROOT / mm_rel).read_text(encoding="utf-8"))
        const_by_kernel = {
            km.group(1): {int(bm.group(2)) for bm in buf_param_re.finditer(km.group(2)) if bm.group(1) == "constant"}
            for km in kernel_re.finditer(mcode)
        }
        for sm in re.finditer(r"setBuffer\s*:[^\]\n]+?\boffset\s*:\s*([^\s\]]+)\s+atIndex\s*:\s*(\d+)", mmcode):
            off_expr, idx = sm.group(1), int(sm.group(2))
            checked_bindings += 1
            if off_expr != "0":
                offenders = [k for k, idxs in const_by_kernel.items() if idx in idxs]
                assert not offenders, f"{mm_rel} binds dynamic offset {off_expr!r} to constant buffer({idx}) in {offenders}"
    assert checked_bindings >= 270


def test_metal_shaders_host_cxx14_syntax_and_const_check():
    """sonar-8t4c: compile the `__METAL_VERSION__` branch of `ds_float.hpp` and all 6 `.metal` shaders under a real
    host C++14 compiler (`-fsyntax-only -std=c++14`) with a minimal `<metal_stdlib>` stub (still not Apple's `xcrun
    metal`, which does not exist on Linux, so address-space keywords are checked separately above; this catches C++14
    syntax, struct member types, arity, and `const`-qualification errors such as passing `device const DsTrajEntry*`
    into a non-`const` parameter)."""
    import shutil
    import subprocess
    import tempfile

    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no host C++ compiler on PATH")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "metal_stdlib").write_text(_MOCK_METAL_STDLIB, encoding="utf-8")
        for metal_rel, _ in _ALL_METAL_PAIRS:
            raw = (REPO_ROOT / metal_rel).read_text(encoding="utf-8")
            cleaned = re.sub(r"\[\[[A-Za-z0-9_]+(?:\([^)]*\))?\]\]", "", raw)
            tu = td_path / (Path(metal_rel).stem + ".cpp")
            tu.write_text("#define __METAL_VERSION__ 300\n" + cleaned, encoding="utf-8")
            res = subprocess.run(
                [
                    cxx,
                    "-fsyntax-only",
                    "-std=c++14",
                    "-Wall",
                    "-Wno-unused-parameter",
                    "-Wno-unused-variable",
                    "-Wno-unknown-pragmas",   # `#pragma METAL fp contract(off)` (ds_float.hpp, sonar-jc0k)
                    f"-I{td_path}",
                    f"-I{REPO_ROOT / 'libs/core/include'}",
                    f"-I{REPO_ROOT / 'libs/sim/include'}",
                    str(tu),
                ],
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"{metal_rel} failed C++14 syntax/type/const check:\n{res.stderr}"

        # Confirm the check catches const-discard bugs (e.g. non-const DsTrajEntry* in ds_trajectory_residual_core):
        bad_inc = td_path / "bad_inc" / "sonar" / "core"
        bad_inc.mkdir(parents=True)
        ds_src = (REPO_ROOT / "libs/core/include/sonar/core/ds_float.hpp").read_text(encoding="utf-8")
        (bad_inc / "ds_float.hpp").write_text(
            ds_src.replace("SONAR_DS_ADDRESS_DEVICE_IN DsTrajEntry*", "SONAR_DS_ADDRESS_DEVICE DsTrajEntry*", 1),
            encoding="utf-8",
        )
        bp_tu = td_path / "backproject_metal.cpp"
        bad_res = subprocess.run(
            [cxx, "-fsyntax-only", "-std=c++14", f"-I{td_path}", f"-I{td_path / 'bad_inc'}", str(bp_tu)],
            capture_output=True,
            text=True,
        )
        assert bad_res.returncode != 0


def test_metal_live_resident_bp_profile_text_and_struct_parity():
    """sonar-cqy6: `live_metal.metal` and `live_metal.mm` define resident `live_bp_row_power_kernel` and
    `live_bp_cell_reduce_kernel` with `DsProfileHeader` (`buffer(10)`), `prof_excess` (`buffer(11)`), `prof_dsin`
    (`buffer(12)`), `ds_reference_delay_profile_core`, `p.angle_margin`, and matching parameter struct layouts."""
    metal = _strip_comments((REPO_ROOT / "libs/live/src/live_metal.metal").read_text(encoding="utf-8"))
    mm = _strip_comments((REPO_ROOT / "libs/live/src/live_metal.mm").read_text(encoding="utf-8"))
    for kname in ("live_bp_row_power_kernel", "live_bp_cell_reduce_kernel"):
        assert f"kernel void {kname}(" in metal
        assert f'live_pso(device, "{kname}")' in mm
    for i, what in ((10, "DsProfileHeader"), (11, "prof_excess"), (12, "prof_dsin")):
        assert re.search(what + r"[^,]*\[\[buffer\(" + str(i) + r"\)\]\]", metal), i
        assert f"atIndex:{i}]" in mm, i
    assert "ds_reference_delay_profile_core(" in metal
    assert "ds_element_delay_f(" in metal and "ds_element_split(" in metal
    assert "p.angle_margin" in metal
    for struct in ("MetalLiveBpRowParams", "MetalLiveBpCellParams"):
        assert _struct_fields(metal, struct) == _struct_fields(mm, struct), struct


def test_metal_synth_two_stage_zero_atomic_pipeline_and_structs():
    """D-367 (sonar-c0gl): `synth_metal.metal` and `synth_metal.mm` implement the 2-stage zero-atomic
    sample-tiled synthesis pipeline (`synth_prepare_pairs_kernel`, `synth_compact_pairs_kernel`,
    `synth_accumulate_tiles_kernel`) with matching `MetalSynthBatchParams` and `MetalPreparedPair`
    layouts, zero atomic_float operations, and threadgroup tile accumulation."""
    metal = _strip_comments((REPO_ROOT / "libs/sim/src/synth_metal.metal").read_text(encoding="utf-8"))
    mm = _strip_comments((REPO_ROOT / "libs/sim/src/synth_metal.mm").read_text(encoding="utf-8"))
    assert "atomic_float" not in metal
    assert "atomic_fetch_add_explicit" not in metal
    for kname in ("synth_prepare_pairs_kernel", "synth_compact_pairs_kernel", "synth_accumulate_tiles_kernel",
                  "synth_accumulate_tiles_parallel_kernel", "synth_add_partials_kernel"):   # the last two: sonar-7n1z
        assert f"kernel void {kname}(" in metal, kname
        assert f'"{kname}"' in mm, kname
    for struct in ("MetalSynthBatchParams", "MetalPreparedPair"):
        assert _struct_fields(metal, struct) == _struct_fields(mm, struct), struct
    assert "threadgroup float s_tile[1024]" in metal
    assert "threadgroup MetalPreparedPair s_pairs[16]" in metal





def test_every_embedded_metal_shader_is_self_contained(tmp_path):
    """sonar-jc0k: the run-time Metal compiler (`newLibraryWithSource:`) has no include path, so each shader must reach
    it with every repository header inlined. Run cmake/SonarEmbedMetal.cmake in script mode on every
    `sonar_embed_metal_shader` call of libs/*/CMakeLists.txt, as the Apple build does, and compile each generated source
    under the host C++14 syntax check with ONLY the mock `<metal_stdlib>` on the include path (no repository headers):
    a header left as `#include "..."`, or one not listed in the CMake call, fails here instead of at the first dispatch
    on a Mac."""
    import shutil
    import subprocess

    cmake = shutil.which("cmake")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cmake is None or cxx is None:
        pytest.skip("no cmake or host C++ compiler on PATH")
    call_re = re.compile(r'sonar_embed_metal_shader\((\w+)\s+"([^"]+)"\s+"([^"]+)"((?:\s+"[^"]+")*)\s*\)')
    calls = []
    for cm in sorted((REPO_ROOT / "libs").glob("*/CMakeLists.txt")):
        def sub(s, cm=cm):
            return s.replace("${CMAKE_CURRENT_BINARY_DIR}", str(tmp_path)).replace("${CMAKE_CURRENT_SOURCE_DIR}",
                                                                                  str(cm.parent))
        for m in call_re.finditer(cm.read_text(encoding="utf-8")):
            calls.append((m.group(1), sub(m.group(2)), sub(m.group(3)), [sub(e) for e in re.findall(r'"([^"]+)"', m.group(4))]))
    shaders = {Path(c[2]).resolve().relative_to(REPO_ROOT).as_posix() for c in calls}
    assert shaders == {m for m, _ in _ALL_METAL_PAIRS}, "every .metal is embedded, and only those"
    driver = tmp_path / "drive.cmake"
    lines = [f'include("{REPO_ROOT}/cmake/SonarEmbedMetal.cmake")']
    for name, out, shader, extras in calls:
        lines.append(f'sonar_embed_metal_shader({name} "{out}" "{shader}" ' + " ".join(f'"{e}"' for e in extras) + ")")
    driver.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = subprocess.run([cmake, f"-DSONAR_REPO_ROOT={REPO_ROOT}", "-P", str(driver)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    mock = tmp_path / "mock"
    mock.mkdir()
    (mock / "metal_stdlib").write_text(_MOCK_METAL_STDLIB, encoding="utf-8")
    for name, out, shader, _ in calls:
        text = Path(out).read_text(encoding="utf-8")
        msl = text.split('R"SONAR_MSL(', 1)[1].rsplit(')SONAR_MSL"', 1)[0]
        assert re.search(r'#include\s+"', msl) is None, f"{shader}: a repository header is still included"
        tu = tmp_path / f"{name}.cpp"
        tu.write_text("#define __METAL_VERSION__ 300\n" + re.sub(r"\[\[[A-Za-z0-9_]+(?:\([^)]*\))?\]\]", "", msl),
                      encoding="utf-8")
        res = subprocess.run([cxx, "-fsyntax-only", "-std=c++14", "-Wno-unknown-pragmas", f"-I{mock}", str(tu)],
                             capture_output=True, text=True)
        assert res.returncode == 0, f"{shader} (embedded as {name}) does not compile alone:\n{res.stderr[:4000]}"

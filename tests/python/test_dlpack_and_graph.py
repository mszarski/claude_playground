"""Zero-copy borrowed DLPack v1.0 tensor views (`__dlpack__`, `__dlpack_device__`) and opt-in
steady-state CUDA Graph capture & replay (`cuda_graph`).

Sources and status:
- DMLC DLPack v1.0 Python & C ABI specification (`__dlpack__`, `__dlpack_device__`, `"dltensor"`
  -> `"used_dltensor"`, Apache-2.0): `confirmed`.
- CUDA Runtime Stream Capture / `cudaGraphExec_t` API: `confirmed`.
- Borrowed zero-allocation `DLTensor` views and steady-state CUDA Graph replay: `DeviceTensorView`,
  `Samples.__dlpack__`, `BackprojectSession` / `LiveChain` integration are our design (`ours`). A
  related idea is in `NVIDIA/cuRF` v0.1.0 (Apache-2.0), read at README / architecture-document level
  only (docs/OPEN_SOURCE.md 3.15).
"""

from __future__ import annotations

import ctypes
import gc
import json
import pathlib

import numpy as np
import pytest

from gpusonar import core, live
from gpusonar.config import load_yaml
from gpusonar.live import LiveChain, cpp_chain_options, program_options
from gpusonar.recon import fls as recon_fls

ROOT = pathlib.Path(__file__).resolve().parents[2]

PyCapsule_GetName = ctypes.pythonapi.PyCapsule_GetName
PyCapsule_GetName.argtypes = [ctypes.py_object]
PyCapsule_GetName.restype = ctypes.c_char_p


def _make_ping(channels: int = 8, samples: int = 4096, *, complex_baseband: bool = False, seed: int = 5):
    rng = np.random.default_rng(seed)
    rec = core.PingRecord()
    s = rec.samples
    if complex_baseband:
        arr = (rng.standard_normal((channels, samples)) + 1j * rng.standard_normal((channels, samples))).astype(
            np.complex64
        )
        s.array = arr
        s.kind = core.SampleKind.ComplexBaseband
        s.sample_rate = 16000.0
        s.center_frequency = 8000.0
    else:
        arr = rng.standard_normal((channels, samples)).astype(np.float32)
        s.array = arr
        s.kind = core.SampleKind.RealPassband
        s.sample_rate = 64000.0
        s.center_frequency = 0.0
    s.start_time = 0.006
    rec.samples = s

    tx = rec.transmit
    wf = tx.waveform
    wf.type = core.WaveformType.Lfm
    wf.f_start = 6000.0
    wf.f_stop = 10000.0
    wf.duration = 0.004
    wf.window_alpha = 0.1
    wf.source_level_db = 190.0
    wf.amplitude = 1.0
    tx.waveform = wf
    tx.time_ns = 1_700_000_000_000_000_000 + seed * 1_000_000_000
    tx.kind = core.TransmitKind.Point
    tx.direction = (0.0, 1.0, 0.0)
    rec.transmit = tx

    geom = rec.geometry
    rx_list = []
    for i in range(channels):
        e = core.Element()
        e.lever_arm = (0.09 * float(i), 0.0, 0.0)
        e.boresight = (0.0, 1.0, 0.0)
        e.beamwidth_az = 1.2
        e.beamwidth_el = float("nan")
        rx_list.append(e)
    geom.rx = rx_list
    tx_el = core.Element()
    tx_el.lever_arm = (0.0, 0.0, 0.0)
    tx_el.boresight = (0.0, 1.0, 0.0)
    tx_el.beamwidth_az = 1.2
    tx_el.beamwidth_el = float("nan")
    geom.tx = tx_el
    rec.geometry = geom

    env = rec.environment
    env.sound_speed = 1500.0
    env.water_depth = 50.0
    rec.environment = env

    rec.set_default_channel_tables()
    return rec


@pytest.mark.parametrize("complex_baseband, expected_dtype", [(False, np.float32), (True, np.complex64)])
def test_samples_dlpack_is_zero_copy_single_use_and_lifetime_safe(complex_baseband, expected_dtype):
    rec = _make_ping(6, 128, complex_baseband=complex_baseband, seed=12)
    assert rec.samples.__dlpack_device__() == (1, 0)

    raw_ptr = rec.samples.data_ptr()
    assert raw_ptr != 0

    arr = np.from_dlpack(rec.samples)
    assert arr.shape == (6, 128)
    assert arr.dtype == expected_dtype
    assert arr.__array_interface__["data"][0] == raw_ptr
    np.testing.assert_array_equal(arr, rec.samples.array)

    # Zero-copy check: mutating via SampleBuffer (rec.samples) reflects immediately in `arr`.
    new_val = np.complex64(3.5 - 2.25j) if complex_baseband else np.float32(-7.5)
    rec.samples[2, 5] = new_val
    assert arr[2, 5] == pytest.approx(new_val)
    assert arr.__array_interface__["data"][0] == rec.samples.data_ptr()

    # Capsule lifecycle per DLPack Python spec: "dltensor" renamed to "used_dltensor" once consumed.
    cap = rec.samples.__dlpack__()
    assert PyCapsule_GetName(cap) == b"dltensor"

    class _OnceHolder:
        def __dlpack__(self, stream=None, **kwargs):
            return cap

        def __dlpack_device__(self):
            return (1, 0)

    holder = _OnceHolder()
    arr2 = np.from_dlpack(holder)
    assert arr2.__array_interface__["data"][0] == raw_ptr
    assert PyCapsule_GetName(cap) == b"used_dltensor"
    with pytest.raises((BufferError, ValueError, RuntimeError)):
        np.from_dlpack(holder)

    # Lifetime safety: dropping both PingRecord and Samples references while holding `arr` must not UAF.
    expected_snapshot = arr.copy()
    del holder, arr2, cap, rec
    gc.collect()
    np.testing.assert_array_equal(arr, expected_snapshot)


def test_dlpack_rejects_copy_true_bad_device_and_cpu_stream():
    rec = _make_ping(4, 64, complex_baseband=False, seed=3)
    with pytest.raises(BufferError, match="copy"):
        rec.samples.__dlpack__(copy=True)
    with pytest.raises(BufferError, match="dl_device"):
        rec.samples.__dlpack__(dl_device=(2, 0))
    with pytest.raises(BufferError, match="stream"):
        rec.samples.__dlpack__(stream=1)


def test_backproject_session_samples_dlpack_and_live_chain_fine_power_dlpack_host():
    rec = _make_ping(8, 2048, complex_baseband=False, seed=21)
    recon_fls.prepare([rec], backend=core.Backend.Host)
    session = core.BackprojectSession([rec])

    s_view = session.samples_dlpack()
    assert s_view.__dlpack_device__() == (1, 0)
    assert s_view.device_type == 1
    assert s_view.dtype == "complex64"
    assert s_view.shape == (rec.samples.n_channels, rec.samples.n_samples)
    assert s_view.data_ptr() != 0

    s_arr = np.from_dlpack(s_view)
    assert s_arr.__array_interface__["data"][0] == s_view.data_ptr()
    np.testing.assert_allclose(s_arr, rec.samples.array, rtol=0, atol=0)

    # Lifetime safety when BackprojectSession is deleted before the borrowed NumPy view.
    snap = s_arr.copy()
    del session, s_view
    gc.collect()
    np.testing.assert_array_equal(s_arr, snap)

    # Both Python and C++ LiveChain engines expose fine_power_dlpack() on host.
    for engine in ("python", "cpp"):
        p = _make_ping(8, 4096, complex_baseband=False, seed=29)
        with LiveChain({"engine": engine, "backend": "host"}) as chain:
            with pytest.raises(RuntimeError, match="fine_power_dlpack"):
                chain.fine_power_dlpack()
            rep = chain.process(p)
            assert "cuda_graph_launches" not in rep
            assert chain.cuda_graph_launches == 0

            f_view = chain.fine_power_dlpack()
            assert f_view.__dlpack_device__() == (1, 0)
            assert f_view.dtype == "float32"
            assert len(f_view.shape) == 2
            assert f_view.shape[0] == len(chain.bearings)
            assert f_view.shape[1] > 0

            f_arr = np.from_dlpack(f_view)
            assert f_arr.__array_interface__["data"][0] == f_view.data_ptr()
            assert f_arr.shape == f_view.shape
            assert np.all(np.isfinite(f_arr)) and np.all(f_arr >= 0.0)

            f_snap = f_arr.copy()
        del chain, f_view
        gc.collect()
        np.testing.assert_array_equal(f_arr, f_snap)


def test_cuda_graph_option_validation_and_option_parity():
    rec = _make_ping(4, 1024, complex_baseband=True, seed=41)
    pts = np.array([[20.0, 5.0, 0.0], [25.0, 8.0, 0.0]], dtype=np.float64)

    with pytest.raises(ValueError, match="cuda_graph"):
        core.backproject([rec], pts, backend=core.Backend.Host, cuda_graph=True)
    with pytest.raises(ValueError, match="cuda_graph"):
        core.backproject([rec], pts, backend=core.Backend.Metal, cuda_graph=True)

    assert core.SampleBuffer is core.Samples
    with pytest.raises(ValueError, match="cuda_graph"):
        core.BackprojectSession([rec], cuda_graph=True, backend=core.Backend.Host)

    sess = core.BackprojectSession([rec], cuda_graph=True)
    assert sess.cuda_graph is True
    with pytest.raises(ValueError, match="cuda_graph"):
        sess.backproject(pts, backend=core.Backend.Host)
    with pytest.raises(ValueError, match="cuda_graph"):
        sess.backproject(pts, backend=core.Backend.Metal)

    for engine in ("python", "cpp"):
        for bad_backend in ("host", "metal"):
            with pytest.raises(ValueError, match="cuda_graph"):
                LiveChain({"engine": engine, "backend": bad_backend, "cuda_graph": True})
        with pytest.raises(ValueError, match="true or false"):
            LiveChain({"engine": engine, "backend": "cuda", "cuda_graph": "yes"})

    with pytest.raises(ValueError, match="cuda_graph"):
        core.LiveChainCpp({"backend": "host", "cuda_graph": True})

    # Unknown-key parity (D-166): misspelling `cuda_grap` suggests `cuda_graph` in both Python and C++.
    with pytest.raises(ValueError, match="did you mean 'cuda_graph'"):
        live.check_keys({"cuda_grap": True})
    with pytest.raises(ValueError, match="did you mean 'cuda_graph'"):
        core.LiveChainCpp({"cuda_grap": True})

    # Option serialization & round-trip parity when cuda_graph=True on backend='cuda'.
    cpp_opts = cpp_chain_options({"backend": "cuda", "cuda_graph": True})
    assert cpp_opts["cuda_graph"] is True
    flat = program_options({"backend": "cuda", "cuda_graph": True})
    assert flat["cuda_graph"] == 1
    via_text = json.loads(core.live_options_from_text("".join(f"{k}={v}\n" for k, v in flat.items())))
    assert via_text["cuda_graph"] is True
    assert "cuda_graph" not in json.loads(core.live_options_from_text(""))

    if not core.cuda_available():
        for engine in ("python", "cpp"):
            with pytest.raises(ValueError, match="cuda_graph"):
                LiveChain({"engine": engine, "backend": "cuda", "cuda_graph": True})
            with pytest.raises(ValueError, match="cuda_graph"):
                LiveChain({"engine": engine, "backend": "auto", "cuda_graph": True})


@pytest.mark.skipif(not core.cuda_available(), reason="CUDA device required for CUDA Graph capture/replay and kDLCUDA views")
def test_cuda_graph_replay_and_device_dlpack_views_match_eager_cuda():
    rec0 = _make_ping(8, 2048, complex_baseband=False, seed=55)
    recon_fls.prepare([rec0], backend=core.Backend.Cuda)
    pts = np.stack(
        [np.linspace(15.0, 45.0, 64), np.linspace(-10.0, 10.0, 64), np.zeros(64)],
        axis=-1,
    )

    eager_sess = core.BackprojectSession([rec0], cuda_graph=False)
    graph_sess = core.BackprojectSession([rec0], cuda_graph=True)

    ref = eager_sess.backproject(pts, interp="linear", backend=core.Backend.Cuda)
    for _ in range(4):
        got = graph_sess.backproject(pts, interp="linear", backend=core.Backend.Cuda)
        np.testing.assert_array_equal(got, ref)
    assert graph_sess.cuda_graph_captures() == 1
    assert graph_sess.cuda_graph_launches() == 3

    s_dev = graph_sess.samples_dlpack(backend="cuda")
    assert s_dev.__dlpack_device__() == (2, 0)
    assert s_dev.dtype == "complex64"
    assert s_dev.data_ptr() != 0

    # Grid change invalidates cached graph and re-captures cleanly.
    pts2 = np.stack(
        [np.linspace(20.0, 50.0, 96), np.linspace(-8.0, 8.0, 96), np.zeros(96)],
        axis=-1,
    )
    ref2 = eager_sess.backproject(pts2, interp="linear", backend=core.Backend.Cuda)
    for _ in range(3):
        got2 = graph_sess.backproject(pts2, interp="linear", backend=core.Backend.Cuda)
        np.testing.assert_array_equal(got2, ref2)
    assert graph_sess.cuda_graph_captures() == 2
    assert graph_sess.cuda_graph_launches() == 5

    # Both LiveChain engines capture/replay steady-state pings identically to eager CUDA.
    base_cfg = load_yaml(ROOT / "configs" / "deploy" / "popoto_vehicle.yaml")["chain"]
    base_cfg.pop("sync", None)
    for engine in ("cpp", "python"):
        cfg_eager = dict(base_cfg, engine=engine, backend="cuda", cuda_graph=False, doa="map", beamformer="backprojection")
        cfg_graph = dict(cfg_eager, cuda_graph=True)
        with LiveChain(cfg_eager) as ch_eager, LiveChain(cfg_graph) as ch_graph:
            for k in range(4):
                pa = _make_ping(16, 4096, complex_baseband=False, seed=200 + k)
                pb = pa.copy()
                ra = ch_eager.process(pa)
                rb = ch_graph.process(pb)
                assert "cuda_graph_launches" not in ra
                assert rb["cuda_graph_launches"] == ch_graph.cuda_graph_launches
                assert ra["detections"] == rb["detections"]
            assert ch_graph.cuda_graph_launches >= 2
            fv = ch_graph.fine_power_dlpack()
            if engine == "cpp":
                assert fv.__dlpack_device__() == (2, 0)
                assert fv.data_ptr() != 0

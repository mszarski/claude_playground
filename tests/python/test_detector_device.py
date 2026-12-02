"""The multiscale detector's statistic on the device (libs/live detector.hpp, multiscale_cells with backend cuda) held to
the host reference on the maps the C++ chain detects on in the benchmark's live case (tools/gpu_benchmark_all.py, group
live: the stacked-row free-field scenario with popoto_long_range[_2row|_3row] and the deployment files' chains).

The maps are those the Python engine hands its detector (its fine map, cell means, window and plan, captured on the way
in), which the engine-parity tests hold to the C++ chain's. On each:
  - the C++ detector on the host gives the NumPy one's detections (the binding is the chain's detector);
  - the binding refuses a negative guard and fewer than one training cell (checked before the plan is read);
  - on a CUDA build with a device, the statistic on the device gives the host's flags and strongest samples, its
    background within 1e-12 of the host's (relative), and the same detections. Skipped otherwise, with the reason.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import gpu_benchmark_all as gba  # noqa: E402

from gpusonar import core, detect  # noqa: E402
from gpusonar.config import load_yaml  # noqa: E402
from gpusonar.live import LiveChain  # noqa: E402

SONARS = {1: "popoto_long_range", 2: "popoto_long_range_2row", 3: "popoto_long_range_3row"}
PINGS = 2
_PINGS_CACHE: dict[int, list] = {}


def _cached_pings(rows: int) -> list:
    if rows not in _PINGS_CACHE:
        _PINGS_CACHE[rows] = list(gba.live_pings(SONARS[rows], PINGS))
    return [r.copy() for r in _PINGS_CACHE[rows]]


def _maps(rows: int, monkeypatch) -> list[dict]:
    chain = load_yaml(ROOT / "configs" / "deploy" / ("popoto_vehicle.yaml" if rows == 1 else "popoto_vehicle_elevation.yaml"))["chain"]
    chain.pop("sync", None)                       # the simulated pings carry no reference (as the benchmark does)
    cfg = dict(chain, engine="python", doa="map", beamformer="backprojection", backend="host")
    seen = []
    real = detect.multiscale

    def capture(fine, cell_mean, fine_ranges, cell_ranges, bearings, guard, train, plan):
        hits, background = real(fine, cell_mean, fine_ranges, cell_ranges, bearings, guard, train, plan)
        seen.append(dict(fine=np.ascontiguousarray(fine, dtype=np.float32), cell_mean=np.ascontiguousarray(cell_mean, dtype=np.float32),
                         fine_ranges=[float(v) for v in fine_ranges], cell_ranges=[float(v) for v in cell_ranges],
                         bearings=[float(v) for v in bearings], guard=int(guard), train=int(train), plan=plan, numpy=hits))
        return hits, background

    monkeypatch.setattr(detect, "multiscale", capture)
    with LiveChain(cfg) as live:
        for r in _cached_pings(rows):
            live.process(r)
    assert len(seen) == PINGS
    return seen


def _run(m: dict, backend: str) -> dict:
    return core.live_multiscale_detect(m["fine"], m["cell_mean"], m["fine_ranges"], m["cell_ranges"], m["bearings"], m["guard"], m["train"],
                                       m["plan"], backend=core.Backend.Cuda if backend == "cuda" else core.Backend.Host)


def _same(a: list, b: list) -> bool:
    return len(a) == len(b) and all(x["range_m"] == y["range_m"] and x["bearing"] == y["bearing"] and x["cells"] == y["cells"]
                                    and x["extent_m"] == y["extent_m"] and x["centroid_range_m"] == y["centroid_range_m"]
                                    and abs(x["snr_db"] - y["snr_db"]) < 1e-5 for x, y in zip(a, b))


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_the_device_statistic_gives_the_hosts_detections_on_the_benchmark_pings(rows, monkeypatch):
    maps = _maps(rows, monkeypatch)
    moved = False
    for m in maps:
        host = _run(m, "host")
        # The binding's detector is the chain's: the NumPy engine's detections on the same map.
        numpy = m["numpy"]
        assert len(host["detections"]) == len(numpy)
        for h, p in zip(host["detections"], numpy):
            assert h["range_m"] == pytest.approx(p.range, abs=1e-6)
            assert h["bearing"] == pytest.approx(p.bearing, abs=1e-9)
            assert h["snr_db"] == pytest.approx(p.snr_db, abs=1e-4)
            # D-158: both engines keep the centroid beside the reported range (the leading edge by default): the elevation,
            # SBL gates, blanking and the burst filter go by it.
            assert h["centroid_range_m"] == pytest.approx(p.centroid_range, abs=1e-6)
            moved = moved or abs(h["centroid_range_m"] - h["range_m"]) > 1e-3
    assert moved                                   # the default range (the leading edge) is not the centroid here
    if not core.cuda_available():
        pytest.skip("the device comparison needs a CUDA build and a device (CUDA " + ("compiled, no device" if core.cuda_compiled() else "not compiled") + ")")
    worst, flagged, found = 0.0, 0, 0
    for m in maps:
        host, dev = _run(m, "host"), _run(m, "cuda")
        assert np.array_equal(host["flag"], dev["flag"])
        assert np.array_equal(host["peak"], dev["peak"])
        level = np.asarray(host["level"])
        worst = max(worst, float(np.max(np.abs(np.asarray(dev["level"]) - level) / np.maximum(np.abs(level), 1e-300))))
        assert _same(host["detections"], dev["detections"]), (host["detections"], dev["detections"])
        flagged += int(np.count_nonzero(host["flag"]))
        found += len(host["detections"])
    print(f"\n{rows} row(s), {len(maps)} pings: {flagged} flagged cells and {found} detections, the same on the device; "
          f"background's largest relative difference {worst:.3g}")
    assert worst < 1e-12
    assert found > 0


def test_the_binding_refuses_a_negative_guard_or_no_training_cells():
    fine, mean = np.ones((2, 40), dtype=np.float32), np.ones((2, 20), dtype=np.float32)
    with pytest.raises(ValueError, match="guard"):
        core.live_multiscale_detect(fine, mean, list(range(40)), list(range(20)), [0.0, 0.1], -1, 4, {})
    with pytest.raises(ValueError, match="train"):
        core.live_multiscale_detect(fine, mean, list(range(40)), list(range(20)), [0.0, 0.1], 1, 0, {})


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_plain_live_chain_keeps_fine_map_device_resident_and_matches_host(rows):
    """sonar-1m4: plain C++ `LiveChain` (`doppler.mode == off`, `beamformer == backprojection`, `cell_statistic == multiscale`)
    computes its fine power map and cell means directly into device memory and runs `multiscale_cells_cuda_resident`
    (`doppler_profile()['detector_resident_calls'] == PINGS`) without downloading the ~2.7 MB fine map on every ping,
    matching `Backend.Host`."""
    import json
    from gpusonar import live
    deploy = load_yaml(ROOT / "configs" / "deploy" / ("popoto_vehicle.yaml" if rows == 1 else "popoto_vehicle_elevation.yaml"))["chain"]
    deploy.pop("sync", None)
    pings = _cached_pings(rows)
    base_opt = live.cpp_chain_options(dict(deploy, doa="map", beamformer="backprojection", backend="host"))
    core.doppler_profile(reset=True)
    host_chain = core.LiveChainCpp(dict(base_opt, backend="host"))
    host_reps = [json.loads(host_chain.process(r.copy())) for r in pings]
    assert core.doppler_profile(reset=True)["detector_resident_calls"] == 0
    assert any(r["detections"] for r in host_reps)
    if not core.cuda_available():
        pytest.skip("the device-resident plain chain test needs a CUDA build and a device (CUDA "
                    + ("compiled, no device" if core.cuda_compiled() else "not compiled") + ")")
    cuda_chain = core.LiveChainCpp(dict(base_opt, backend="cuda"))
    cuda_reps = [json.loads(cuda_chain.process(r.copy())) for r in pings]
    assert core.doppler_profile(reset=True)["detector_resident_calls"] == PINGS
    for hr, cr in zip(host_reps, cuda_reps):
        assert len(hr["detections"]) == len(cr["detections"])
        for hd, cd in zip(hr["detections"], cr["detections"]):
            assert hd["range_m"] == pytest.approx(cd["range_m"], abs=1e-5)
            assert hd["bearing_deg"] == pytest.approx(cd["bearing_deg"], abs=1e-5)
            assert hd["snr_db"] == pytest.approx(cd["snr_db"], abs=1e-4)
        assert [(t["id"], t["kind"]) for t in hr["tracks"]] == [(t["id"], t["kind"]) for t in cr["tracks"]]


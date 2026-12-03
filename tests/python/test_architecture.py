"""The backend table and diagrams in docs/ARCHITECTURE.md are drawn from tools/architecture_diagrams.py.
Every stage listed there with a CUDA implementation must really take a backend argument, and all nine
generated PNGs under docs/architecture/ must exist, have valid PNG dimensions, and be embedded in
docs/ARCHITECTURE.md."""

import importlib.util
import inspect
import json
import pathlib
import struct

import gpusonar as gs
from gpusonar import detect, doppler, flank, recon
from gpusonar.live import LiveChain

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("arch", ROOT / "tools" / "architecture_diagrams.py")
arch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(arch)

EXPECTED_DIAGRAMS = (
    "dataflow.png",
    "backends.png",
    "deployment.png",
    "deployment_build.png",
    "live_chain.png",
    "sim_calibration.png",
    "simulation_chain.png",
    "real_chains.png",
    "how_it_works.png",
)


def _png_dimensions(path: pathlib.Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert len(head) == 24 and head[:8] == b"\x89PNG\r\n\x1a\n", f"invalid PNG header: {path}"
    assert head[12:16] == b"IHDR", f"missing IHDR chunk: {path}"
    width, height = struct.unpack(">II", head[16:24])
    return width, height


def test_stages_listed_with_a_gpu_implementation_take_a_backend():
    with_cuda = {stage for _, stage, _, cuda, _, _ in arch.STAGES if cuda}
    # Eleven: ten CUDA translation units under libs/ (checked by tools/software_diagrams.py) plus
    # stacked-row elevation steering on the backprojection kernel (backproject_cuda.cu):
    #   1. synth_cuda.cu (echo synthesis)
    #   2. reverb_cuda.cu (boundary reverberation)
    #   3. dsp_cuda.cu (baseband + pulse compression)
    #   4. backproject_cuda.cu (backprojection imaging/maps)
    #   5. beamform_cuda.cu (far-field & MVDR beamformers, D-122)
    #   6. delay_cuda.cu (SAS motion delay estimation, D-148)
    #   7. cfar_cuda.cu (cell-averaging CFAR)
    #   8. detector_cuda.cu (multiscale cell statistic + DetectorHullKernel, D-150, D-288)
    #   9. doppler_cuda.cu (batched sweep bank + tone filter bank, D-242, D-287)
    #  10. doa_cuda.cu (sparse Bayesian bearings)
    #  11. stacked-row elevation steering (backproject_cuda.cu)
    assert len(with_cuda) == 11
    assert "Batched Doppler: sweep bank and tone filter bank" in with_cuda
    for unit in (
        "libs/sim/src/synth_cuda.cu",
        "libs/sim/src/reverb_cuda.cu",
        "libs/dsp/src/dsp_cuda.cu",
        "libs/recon/src/backproject_cuda.cu",
        "libs/live/src/beamform_cuda.cu",
        "libs/motion/src/delay_cuda.cu",
        "libs/detect/src/cfar_cuda.cu",
        "libs/live/src/detector_cuda.cu",
        "libs/live/src/doppler_cuda.cu",
        "libs/live/src/doa_cuda.cu",
    ):
        assert (ROOT / unit).is_file(), unit
    assert "backend" in inspect.signature(flank.farfield_beamform).parameters and "backend" in inspect.signature(flank.mvdr_beamform).parameters
    assert "backend" in gs.core.live_multiscale_detect.__doc__                    # the multiscale statistic (+ DetectorHullKernel)
    assert "backend" in gs.core.live_sweep_bank.__doc__                           # C++ sweep_bank_stage batched Doppler bank
    assert "backend" in gs.core.live_tone_stage.__doc__                           # C++ tone_stage Doppler filter bank
    assert "backend" in inspect.signature(doppler.batched_maps).parameters        # Python wrapper around core.live_sweep_bank
    assert "backend" in inspect.signature(doppler.tone_stage).parameters          # Python wrapper around core.live_tone_stage
    from gpusonar import motion
    assert "cuda" in motion.DELAY_BACKENDS and motion.MotionOptions().delay_backend == "numpy"   # opt-in device delays
    from gpusonar import elevation
    assert "backend" in inspect.signature(elevation.profile).parameters           # elevation steers with the backprojection kernel, host or CUDA
    assert "backend" in inspect.signature(__import__("gpusonar.sim.reverb", fromlist=["x"]).add_reverberation).parameters   # reverberation
    assert "backend" in gs.core.doa_gate.__doc__                                   # sparse Bayesian bearings
    assert "backend" in inspect.signature(recon.prepare).parameters                # conditioning
    assert "backend" in inspect.signature(detect.cfar).parameters                  # CFAR
    assert "backend" in gs.core.backproject.__doc__ and "backend" in gs.core.synthesize_into.__doc__
    assert "backend" in inspect.signature(recon.fan_image).parameters              # what flank.backprojection_map calls
    assert flank.backprojection_map.__doc__


def test_live_chain_defaults_to_the_kernels_that_have_a_gpu_build():
    chain = LiveChain()
    assert chain.cfg["beamformer"] == "backprojection" and chain.cfg["backend"] == "auto"
    assert chain.backend == (gs.core.Backend.Cuda if gs.cuda_available() else gs.core.Backend.Host)
    chain.close()


def test_all_nine_architecture_diagrams_exist_have_valid_dimensions_and_are_referenced():
    arch_dir = ROOT / "docs" / "architecture"
    arch_md = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    actual = tuple(sorted(p.name for p in arch_dir.glob("*.png")))
    assert actual == tuple(sorted(EXPECTED_DIAGRAMS)), f"unexpected PNG set in docs/architecture/: {actual}"
    for name in EXPECTED_DIAGRAMS:
        img = arch_dir / name
        assert img.is_file() and img.stat().st_size > 20_000, f"{name} missing or suspiciously small"
        w, h = _png_dimensions(img)
        assert w >= 1200 and h >= 500, f"{name} dimensions too small: {w}x{h}"
        assert f"architecture/{name}" in arch_md, f"architecture/{name} not referenced in docs/ARCHITECTURE.md"

    for doc in ("ARCHITECTURE.md", "DEPLOYMENT.md", "SIM_CALIBRATION.md"):
        text = (ROOT / "docs" / doc).read_text(encoding="utf-8")
        for name in EXPECTED_DIAGRAMS:
            rel = f"architecture/{name}"
            if rel in text:
                assert (ROOT / "docs" / rel).exists(), rel
    for tool in ("sonar_live.py", "sonar_live_hsb.py", "sonar_run.py", "inspect_tap.py", "calibrate_sim.py", "architecture_diagrams.py"):
        assert (ROOT / "tools" / tool).exists(), tool
    assert (ROOT / "configs" / "deploy" / "popoto_vehicle.yaml").exists()


def test_live_chain_diagram_marks_gpu_stages_as_the_code_and_the_benchmark_have_them():
    """LIVE_STAGES is what docs/architecture/live_chain.png is drawn from."""
    cuda = {key for key, _, _, on_gpu, _ in arch.LIVE_STAGES if on_gpu}
    assert cuda == {"prepare", "doppler", "map", "cfar", "sbl", "elevation"}
    assert "backend" in inspect.signature(recon.prepare).parameters and "backend" in inspect.signature(detect.cfar).parameters
    assert "backend" in inspect.signature(doppler.batched_maps).parameters and "backend" in gs.core.live_sweep_bank.__doc__
    assert "backend" in gs.core.doa_gate.__doc__ and "backend" in gs.core.backproject.__doc__
    # The benchmark the document quotes timed the chain with 1, 2 and 3 rows on both backends.
    bench = json.loads((ROOT / "docs" / "benchmarks" / "gpu_benchmark_all_l4.json").read_text(encoding="utf-8"))
    live = {c["sizes"]["rows"]: c for c in bench["cases"] if c["group"] == "live" and c["case"].endswith("engine cpp, doa map, backprojection")}
    assert set(live) == {1, 2, 3} and all(c["cuda_s"] < c["host_s"] for c in live.values())
    text = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for rows, digits in ((1, "0.015"), (2, "0.028"), (3, "0.040")):
        assert f"{live[rows]['cuda_s']:.3f}" == digits and digits in text
    # D-287 L4 sweep-bank benchmark timings quoted alongside the baseline timings.
    for digits in ("0.213", "0.250", "0.152", "0.188"):
        assert digits in text, f"missing D-287 timing {digits} in ARCHITECTURE.md"
    for name in ("architecture/live_chain.png", "architecture/deployment_build.png"):
        assert name in text and (ROOT / "docs" / name).exists()
    assert [e for _, _, e, _, _ in arch.LIVE_STAGES].count("cpp") == 1              # doa: sbl runs the C++ engine


def test_wave1_feeds_meshes_oracles_dlpack_and_cuda_graph_documented_and_wired():
    """Wave 1/2 ocean feeds, 3-D meshes, N-layer/shear wave oracles, DLPack, and CUDA Graph appear in STAGES & ARCHITECTURE.md."""
    stage_names = {stage for _, stage, _, _, _, _ in arch.STAGES}
    stage_notes = {note for _, _, _, _, _, note in arch.STAGES}
    assert any("Ocean & seabed feeds" in s for s in stage_names)
    assert any("3-D triangle meshes" in s for s in stage_names)
    assert any("wave oracles" in s for s in stage_names)
    assert any("analog filter" in s for s in stage_names)
    assert any("DLPack views" in s for s in stage_names)
    assert any("layered (U,W)" in n for n in stage_notes)
    assert any("bounce, scooter, krakenc" in n for n in stage_notes)

    # Zero-copy DLPack & opt-in CUDA Graph bindings must exist in code as documented.
    assert hasattr(gs.core.SampleBuffer, "__dlpack__") and hasattr(gs.core.SampleBuffer, "__dlpack_device__")
    assert hasattr(gs.core.BackprojectSession, "samples_dlpack")
    assert "cuda_graph" in gs.core.backproject.__doc__
    chain = LiveChain()
    assert chain.cfg["cuda_graph"] is False
    assert hasattr(chain, "fine_power_dlpack")
    chain.close()

    arch_md = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for token in (
        "environment_feeds.py",
        "fetch_environment.py",
        "cast_anchor_local",
        "mesh_targets.py",
        "MeshBVH",
        "layered_reflection",
        "scooter.exe",
        "bounce.exe",
        "analog_filter",
        "__dlpack__",
        "samples_dlpack",
        "fine_power_dlpack",
        "cuda_graph",
    ):
        assert token in arch_md, f"missing {token!r} in docs/ARCHITECTURE.md"


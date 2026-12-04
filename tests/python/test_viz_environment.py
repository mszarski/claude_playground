"""The environment, field, arrivals and noise figures draw the data they are given (gpusonar/viz/environment.py; sonar-z5oc).

Headless (Agg). Data are read back from the artists, never from pixels. The image-source TL of water with no bottom is
checked against the two-path closed form (direct path and surface image, flat pressure-release surface: ours, textbook).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gpusonar import ambient  # noqa: E402
from gpusonar import envbuild as eb  # noqa: E402
from gpusonar.viz import environment as V  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _labels(ax):
    return ax.get_xlabel(), ax.get_ylabel()


def test_image_source_tl_is_the_two_path_closed_form_and_the_map_holds_it():
    env = eb.build("open", sound_speed_m_s=1500.0)                      # no bottom: direct path and surface image
    r, z, f, zs = np.array([100.0, 300.0, 700.0]), np.array([5.0, 20.0]), 1500.0, 10.0
    tl = V.transmission_loss_grid(env, f, zs, r, z, absorption=False)
    k = 2 * np.pi * f / 1500.0
    rr, zz = np.meshgrid(r, z)
    r1, r2 = np.hypot(rr, zz - zs), np.hypot(rr, zz + zs)
    want = -20 * np.log10(np.abs(np.exp(-1j * k * r1) / r1 - np.exp(-1j * k * r2) / r2))
    assert np.allclose(tl, want, atol=1e-6)
    ax = V.tl_field(r, z, tl, env=env)
    assert np.allclose(ax.images[0].get_array(), tl)
    assert _labels(ax) == ("range (m)", "depth (m)")
    assert ax.images[0].get_cmap().name == V.TL_CMAP
    assert ax.figure.axes[-1].get_ylabel() == "TL (dB re 1 m)"


def test_environment_section_draws_the_site():
    env = eb.build("s", water_depth_m=50.0, water=eb.pairs([0.0, 50.0], [1510.0, 1490.0]), bottom=eb.seabed("sand"))
    bathy = [[0.0, 50.0], [500.0, 60.0], [1000.0, 45.0]]
    ax = V.environment_section(env, max_range_m=1000.0, sources=[(0.0, 10.0)], receivers=[(800.0, 30.0)], bathymetry=bathy,
                               altimetry=[[0.0, 0.0], [1000.0, 0.5]])
    assert _labels(ax) == ("range (m)", "depth (m)")
    lines = {ln.get_label(): ln for ln in ax.lines}
    assert np.allclose(lines["surface"].get_ydata(), [0.0, 0.5])
    assert any(len(ln.get_ydata()) == 3 and np.allclose(ln.get_ydata(), [50.0, 60.0, 45.0]) for ln in ax.lines)
    assert lines["source"].get_xydata().tolist() == [[0.0, 10.0]] and lines["receiver"].get_xydata().tolist() == [[800.0, 30.0]]
    assert "medium_sand" in " ".join(t.get_text() for t in ax.get_legend().get_texts())
    img = ax.images[0].get_array()
    assert img[0, 0] == pytest.approx(1510.0) and img[-1, 0] < 1495.0      # shaded by the profile
    pax = V.profile(env, interpolation="pchip")
    assert pax.get_xlabel() == "sound speed (m/s)" and np.allclose(pax.lines[1].get_xdata(), [1510.0, 1490.0])


def test_arrivals_transfer_function_and_impulse_response():
    t, a = np.array([0.010, 0.0123, 0.015]), np.array([1e-2, -5e-3, 2e-3 + 1e-3j])
    ax = V.arrivals_stick(t, a)
    assert np.allclose(ax.lines[0].get_xdata(), t * 1e3) and np.allclose(ax.lines[0].get_ydata(), 20 * np.log10(np.abs(a)))
    assert _labels(ax) == ("delay (ms)", "level (dB re 1 m)")
    f = np.linspace(100.0, 2000.0, 11)
    h = V.transfer_function(t, a, f)
    assert h[3] == pytest.approx(np.sum(a * np.exp(-2j * np.pi * f[3] * t)))   # as Arrivals.pressure
    tt, hr = V.impulse_response(t, a, 48000.0)
    assert hr.sum() == pytest.approx(a.real.sum()) and tt[0] == pytest.approx(t[0])
    assert V.plot_transfer(f, h).get_ylabel() == "|H| (dB re 1 m)"
    assert V.plot_impulse(tt, hr).get_xlabel() == "time (ms)"
    assert V.arrivals_angles(t, [0.1, -0.1, 0.2]).get_ylabel().startswith("arrival angle (deg")


def test_noise_spectrum_draws_each_component_and_the_total():
    f = np.geomspace(10.0, 1e5, 50)
    ax = V.noise_spectrum(f, 8.0, 0.2)
    lines = {ln.get_label(): ln.get_ydata() for ln in ax.lines}
    parts = ambient.components_db(f, 8.0, 0.2)
    for name in ambient.COMPONENTS:
        assert np.allclose(lines[name], parts[name])
    assert np.array_equal(lines["total"], ambient.ambient_spectrum_db(f, 8.0, 0.2))
    assert ax.get_ylabel() == "spectrum level (dB re 1 uPa^2/Hz)" and ax.get_xscale() == "log"


def test_comparisons_share_one_scale_and_the_overview_omits_the_map_without_coordinates():
    r, z = np.linspace(10, 100, 5), np.linspace(1, 9, 4)
    a, b = np.full((4, 5), 40.0), np.full((4, 5), 70.0)
    axes = V.compare_maps(r, z, {"one": a, "two": b})
    assert axes[0].images[0].get_clim() == axes[1].images[0].get_clim()
    ax = V.compare_cuts(r, {"one": a[0], "two": b[0]}, depth_m=1.0)
    assert [ln.get_label() for ln in ax.lines] == ["one", "two"] and ax.get_ylabel() == "TL (dB re 1 m)"
    env = eb.build("s", water_depth_m=10.0, water=eb.isovelocity(1500.0), bottom="clay")
    assert len(V.overview(env, r, z, a).axes) == 3                     # TL, its colour bar, the section
    assert len(V.overview(env, r, z, a, track_lat_lon=[[36.6, -122.1], [36.7, -122.0]]).axes) == 4

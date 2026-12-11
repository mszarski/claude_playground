"""Record container from Python: round trip, validator, and plain-h5py readability."""

import h5py
import numpy as np

import gpusonar as gs
from conftest import make_record


def test_round_trip(tmp_path, record):
    path = str(tmp_path / "a.h5")
    opts = gs.WriterOptions()
    opts.config_yaml = "sonar: test\n"
    with gs.RecordWriter(path, opts) as w:
        assert w.write(record) == 0
        w.write_truth("points", np.arange(6.0).reshape(2, 3))
    reader = gs.RecordReader(path)
    assert len(reader) == 1
    assert reader.info.schema_version == gs.core.SCHEMA_VERSION
    assert reader.info.config_yaml == "sonar: test\n"
    back = reader.read(0)
    np.testing.assert_array_equal(back.samples.array, record.samples.array)
    assert back.samples.array.dtype == np.complex64
    assert back.metadata.array_id == "test"
    assert back.geometry.rx[3].lever_arm == record.geometry.rx[3].lever_arm
    np.testing.assert_array_equal(reader.read_truth("points"), np.arange(6.0).reshape(2, 3))
    assert gs.validate_file(path).ok


def test_real_samples_round_trip(tmp_path):
    rec = make_record(complex_data=False)
    path = str(tmp_path / "r.h5")
    with gs.RecordWriter(path) as w:
        w.write(rec)
    back = gs.RecordReader(path).read(0)
    assert back.samples.kind == gs.SampleKind.RealPassband
    assert back.samples.array.dtype == np.float32
    np.testing.assert_array_equal(back.samples.array, rec.samples.array)


def test_file_is_readable_with_plain_h5py(tmp_path, record):
    """The container is documented HDF5: no gpusonar code is needed to read it."""
    path = str(tmp_path / "b.h5")
    with gs.RecordWriter(path) as w:
        w.write(record)
    with h5py.File(path, "r") as f:
        assert f.attrs["schema_name"] == "gpusonar.record"
        ping = f["pings/00000000"]
        samples = ping["samples"][...]
        assert samples.dtype == np.complex64
        np.testing.assert_array_equal(samples, record.samples.array)
        assert ping.attrs["sample_rate"] == 64000.0
        assert ping["geometry/rx_lever_arm"].shape == (4, 3)
        assert ping["transmit"].attrs["f_stop"] == 10000.0


def test_validator_reports_field_paths(record):
    assert gs.validate(record).ok
    env = record.environment
    env.sound_speed = -5.0
    record.environment = env
    report = gs.validate(record)
    assert not report.ok
    assert any(i.field == "environment.sound_speed" for i in report.issues)


def test_rx_positions_follow_pose(record):
    geo = record.geometry
    pose = geo.rx_pose
    pose.position = (10.0, 0.0, -5.0)
    pose.rpy = (0.0, 0.0, np.pi / 2)  # heading east: the along-body array now runs east
    pose.velocity = (0.0, 1.0, 0.0)
    geo.rx_pose = pose
    record.geometry = geo
    p0 = record.rx_positions()
    np.testing.assert_allclose(p0[:, 0], 10.0, atol=1e-12)
    np.testing.assert_allclose(p0[:, 1], 0.094 * np.arange(4), atol=1e-12)
    p1 = record.rx_positions(2.0)
    np.testing.assert_allclose(p1[:, 1] - p0[:, 1], 2.0, atol=1e-12)


def test_environment_section_round_trip_h5py_and_backward_compat(tmp_path, record):
    rec = record.copy()
    env = rec.environment
    env.sound_speed = 1500.0
    sec = env.section
    sec.azimuth = [0.0, float(np.pi / 2.0)]
    sec.range = [0.0, 1000.0]
    sec.depth = [0.0, 50.0, 100.0]
    sec.speed = [1500.0, 1495.0, 1490.0, 1480.0, 1480.0, 1481.0,
                 1500.0, 1495.0, 1490.0, 1500.0, 1495.0, 1490.0]
    sec.sigma = [0.5] * 12
    sec.bathymetry = [100.0, 90.0, 100.0, 100.0]
    sec.bottom_speed = [1650.0, 1750.0, 1650.0, 1650.0]
    sec.bottom_density = [1.9, 2.0, 1.9, 1.9]
    sec.bottom_attenuation = [0.8, 0.6, 0.8, 0.8]
    sec.bundle_id = "test_bundle"
    sec.provenance = '{"source":"test"}'
    env.section = sec
    rec.environment = env
    assert gs.validate(rec).ok

    path = str(tmp_path / "sec.h5")
    with gs.RecordWriter(path) as w:
        w.write(rec)
    with h5py.File(path, "r") as f:
        assert (f.attrs["schema_version_major"], f.attrs["schema_version_minor"]) == (1, 2)
        g = f["pings/00000000/environment/section"]
        assert g["speed"].shape == (2, 2, 3)
        assert g["bathymetry"].shape == (2, 2)
        assert g.attrs["bundle_id"] == "test_bundle"

    back = gs.RecordReader(path).read(0)
    assert list(back.environment.section.speed) == list(rec.environment.section.speed)
    assert list(back.environment.section.bathymetry) == list(rec.environment.section.bathymetry)
    assert back.environment.section.bundle_id == "test_bundle"

    # Backward compatibility: a 1.1.0 file without environment/section reads cleanly with empty section.
    p11 = str(tmp_path / "v11.h5")
    with gs.RecordWriter(p11) as w:
        w.write(record)
    with h5py.File(p11, "r+") as f:
        f.attrs["schema_version_minor"] = np.int64(1)
        assert "section" not in f["pings/00000000/environment"]
    r11 = gs.RecordReader(p11)
    assert r11.info.schema_version == (1, 1, 0)
    b11 = r11.read(0)
    assert b11.environment.section.empty()
    assert gs.validate_file(p11).ok


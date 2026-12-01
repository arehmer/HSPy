# -*- coding: utf-8 -*-
"""
hspy.cv.distortion: readers, alignment and comparison, checked with the Zemax
sample file and synthetic Polartester data.

Run with:
    python -m pytest tests/test_distortion.py
"""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from hspy.cv import HTPA_Undistorter
from hspy.cv.distortion import (GridDistortionData, DistortionComparison, RadialModel,
                                read_zemax_grid_distortion,
                                read_polartester_measurement_data)

ZEMAX_SAMPLE = (Path(__file__).parents[1] / 'examples' / 'data_samples'
                / 'ZemaxGridDistortion_HTPA60x40d_L1k4_0k9_UHiS.txt')


@pytest.fixture(scope='module')
def zemax():
    return read_zemax_grid_distortion(ZEMAX_SAMPLE)


# ---------------------------------------------------------------------- #
# Zemax
# ---------------------------------------------------------------------- #
def test_zemax_file_is_read_as_regular_grid(zemax):
    assert len(zemax) == 61 * 61
    assert zemax.is_regular
    assert zemax.frame == 'sensor'
    assert zemax.f == pytest.approx(zemax.meta['abcd']['A'], rel=1e-3)
    assert list(zemax.extra.columns) == ['i', 'j']


def test_undistorter_maps_are_identical_to_the_legacy_import(zemax):
    legacy = HTPA_Undistorter(60, 40, 0.045)
    legacy.import_GridDistortionData(ZEMAX_SAMPLE)

    new = HTPA_Undistorter(60, 40, 0.045)
    new.set_GridDistortionData(zemax)

    for a, b in zip(legacy.estimate_mapping(), new.estimate_mapping()):
        np.testing.assert_array_equal(a, b)


def test_undistorter_rejects_scattered_data(zemax):
    scattered = GridDistortionData(zemax.field[::7], zemax.real[::7], f=zemax.f)
    with pytest.raises(ValueError):
        HTPA_Undistorter(60, 40, 0.045).set_GridDistortionData(scattered)


def test_real_at_reproduces_grid_points_and_is_nan_outside(zemax):
    np.testing.assert_array_equal(zemax.real_at(zemax.predicted), zemax.real)

    outside = zemax.real_at(np.array([[10.0, 0.0]]))
    assert np.all(np.isnan(outside))


def test_radial_model_fits_the_zemax_table(zemax):
    model = RadialModel.from_grid_distortion_data(zemax)
    assert np.abs(model.real_at(zemax.field) - zemax.real).max() < 1e-4


# ---------------------------------------------------------------------- #
# Polartester (synthetic)
# ---------------------------------------------------------------------- #
W = H = 8
PITCH = 0.1                    # mm
PHI0 = 30.0                    # deg
CENTER = np.array([0.02, -0.01])  # mm
MM_PER_RAD = 0.9               # equidistant lens, r = 0.9 mm * theta


def _true_sensor_directions():
    """Direction (sensor frame) of every pixel centre for the synthetic lens."""
    k = np.arange(W * H)
    real = np.column_stack([(k % W - (W - 1) / 2) * PITCH, ((H - 1) / 2 - k // W) * PITCH])
    u = real - CENTER
    theta = np.hypot(u[:, 0], u[:, 1]) / MM_PER_RAD
    az = np.arctan2(u[:, 1], u[:, 0])
    return np.column_stack([np.sin(theta) * np.cos(az),
                            np.sin(theta) * np.sin(az),
                            np.cos(theta)])


def _write_synthetic_scan(path):
    """Pan/roll scan of a point source seen through the synthetic lens."""
    d_sensor = _true_sensor_directions()
    # Stage frame = sensor frame rotated back by PHI0 about the optical axis
    a = np.radians(-PHI0)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    d_stage = d_sensor @ rot.T

    pans = np.arange(0, 41, 1.0)
    rolls = np.arange(0, 360, 3.0)
    sigma = np.radians(3.0)
    rng = np.random.default_rng(0)

    def frame(pan, roll):
        p, r = np.radians(pan), np.radians(roll)
        s = np.array([np.sin(p) * np.cos(r), np.sin(p) * np.sin(r), np.cos(p)])
        ang = np.arccos(np.clip(d_stage @ s, -1, 1))
        return 1.0 + np.exp(-ang ** 2 / (2 * sigma ** 2))

    def line(pan, roll, values):
        return f'{roll:09.5f} {pan:09.5f} ' + ' '.join(f'{v:.8f}' for v in values)

    lines = ['10 ArrayType', f'{len(rolls):05d} AnzX', f'{len(pans):05d} AnzY',
             line(0, 0, frame(0, 0))]                      # leading duplicate
    lines += [line(p, r, frame(p, r)) for p in pans for r in rolls]
    lines += [line(pans[-1], rolls[-1], 1.0 + 1e-3 * rng.standard_normal(W * H))
              for _ in range(20)]                          # noise record
    path.write_text('\r\n'.join(lines) + '\r\n')


@pytest.fixture(scope='module')
def synthetic_measurement(tmp_path_factory):
    path = tmp_path_factory.mktemp('polartester') / 'synthetic.TXT'
    _write_synthetic_scan(path)
    return read_polartester_measurement_data(path, W, H, PITCH, use_cache=False)


def test_alignment_recovers_rotation_and_principal_point(synthetic_measurement):
    result = synthetic_measurement.meta['alignment']
    assert result.phi0 == pytest.approx(PHI0, abs=0.2)
    assert result.cx == pytest.approx(CENTER[0], abs=0.003)
    assert result.cy == pytest.approx(CENTER[1], abs=0.003)


def test_aligned_directions_match_the_synthetic_lens(synthetic_measurement):
    m = synthetic_measurement
    assert m.frame == 'sensor'
    truth = _true_sensor_directions()[m.extra['pixel'].to_numpy()]
    ang = np.degrees(np.arccos(np.clip(np.sum(m.directions * truth, axis=1), -1, 1)))
    assert ang.max() < 0.3
    # image points are relative to the fitted principal point
    k = m.extra['pixel'].to_numpy()
    x = (k % W - (W - 1) / 2) * PITCH - m.meta['alignment'].cx
    np.testing.assert_allclose(m.real[:, 0], x)


# ---------------------------------------------------------------------- #
# Comparison
# ---------------------------------------------------------------------- #
def _measured_from(zemax, scale=1.0):
    rng = np.random.default_rng(1)
    field = rng.uniform(-45, 45, size=(300, 2))
    field[0] = [55, 0]                     # outside the Zemax grid (+-51.85 deg)
    real = zemax.real_at(zemax.f * np.tan(np.radians(field))) * scale
    real[0] = [1.0, 0.0]
    return GridDistortionData(field, real, frame='sensor')


def test_comparison_of_reference_with_itself_is_zero(zemax):
    c = DistortionComparison(zemax, _measured_from(zemax), 0.045)
    s = c.summary()
    assert s['n_inside'] == 299
    assert not c.inside[0]
    assert s['rms'] < 1e-9
    assert s['scale'] == pytest.approx(1.0)


def test_comparison_finds_a_scale_error_as_purely_radial(zemax):
    c = DistortionComparison(zemax, _measured_from(zemax, scale=1.05), 0.045)
    s = c.summary()
    assert s['scale'] == pytest.approx(1.05)
    assert s['rms_tangential'] < 1e-9
    assert s['rms_radial'] > 0.1

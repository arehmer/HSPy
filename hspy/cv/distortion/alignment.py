"""
Alignment of measured directions (stage frame) to the sensor frame.

The stage angles of a measurement are not aligned with the array: the roll
zero is rotated against the array columns, and the optical axis does not meet
the array exactly in its centre. Both are estimated here, using only the
assumption of a rotationally symmetric lens:

    real - c  =  r(psi) * (cos(az + phi0), sin(az + phi0))

    c      : principal point (mm, relative to the array centre)
    phi0   : rotation of the stage directions about the optical axis
    psi    : off-axis angle of the measured direction
    az     : azimuth of the measured direction in the stage frame
    r      : auxiliary RadialModel, fitted jointly but not used afterwards

No reference (e.g. Zemax) data enter this fit, so the alignment does not pull
the measurement towards the reference.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .grid import GridDistortionData
from .models import RadialModel


@dataclass
class AlignmentResult:
    phi0: float          # deg, rotation of the stage directions about the optical axis
    cx: float            # mm, principal point relative to the array centre
    cy: float            # mm
    phi0_std: float      # deg, 1 sigma
    cx_std: float        # mm
    cy_std: float        # mm
    rms: float           # mm, rms of the 2D fit residual
    radial_model: RadialModel


def _fit(real, psi, az, n_terms):
    """Least-squares fit of phi0, c and the radial coefficients."""
    # Start values: rotation from the mean azimuth difference, centre 0,
    # radial coefficients from a fit around the array centre
    r = np.hypot(real[:, 0], real[:, 1])
    az_img = np.arctan2(real[:, 1], real[:, 0])
    phi0 = np.angle(np.sum(r * np.exp(1j * (az_img - az))))
    coef = RadialModel.fit(psi, r, n_terms).coef

    def residual(p):
        model = RadialModel(p[3:])
        rr = model.r(psi)
        return np.concatenate([p[1] + rr * np.cos(az + p[0]) - real[:, 0],
                               p[2] + rr * np.sin(az + p[0]) - real[:, 1]])

    return least_squares(residual, np.concatenate([[phi0, 0.0, 0.0], coef]))


def fit_alignment(gdd, n_terms=4):
    """
    Estimate rotation and principal point of measured data in the stage frame.

    Returns the aligned GridDistortionData (field_coordinates 'sensor', directions rotated
    by phi0, real points relative to the principal point) and an
    AlignmentResult.
    """
    if gdd.field_coordinates != 'stage':
        raise ValueError("fit_alignment() needs data with field_coordinates='stage'!")

    s = gdd.directions
    psi = gdd.psi
    az = np.arctan2(s[:, 1], s[:, 0])

    sol = _fit(gdd.real, psi, az, n_terms)
    n = len(gdd)
    rms = np.sqrt(np.sum(sol.fun ** 2) / n)

    # A mirrored data set cannot be fixed by a rotation; warn if it fits better
    sol_mirrored = _fit(gdd.real, psi, -az, n_terms)
    rms_mirrored = np.sqrt(np.sum(sol_mirrored.fun ** 2) / n)
    if rms_mirrored < 0.5 * rms:
        warnings.warn(f'Mirrored roll direction fits better (rms {rms_mirrored:.4f} mm '
                      f'vs. {rms:.4f} mm). Check the roll sign.')

    # 1 sigma uncertainties from the Jacobian
    dof = sol.fun.size - sol.x.size
    cov = np.sum(sol.fun ** 2) / dof * np.linalg.inv(sol.jac.T @ sol.jac)
    std = np.sqrt(np.diag(cov))

    phi0, cx, cy = sol.x[:3]
    result = AlignmentResult(phi0=np.degrees(phi0), cx=cx, cy=cy,
                             phi0_std=np.degrees(std[0]), cx_std=std[1], cy_std=std[2],
                             rms=rms, radial_model=RadialModel(sol.x[3:]))

    # Rotate the directions about the optical axis and move the origin of the
    # image points to the principal point
    rot = np.array([[np.cos(phi0), -np.sin(phi0), 0],
                    [np.sin(phi0), np.cos(phi0), 0],
                    [0, 0, 1]])
    aligned = GridDistortionData.from_directions(s @ rot.T,
                                                 gdd.real - [cx, cy],
                                                 f=gdd.f,
                                                 field_coordinates='sensor',
                                                 extra=gdd.extra,
                                                 meta=gdd.meta)
    aligned.meta['alignment'] = result

    return aligned, result

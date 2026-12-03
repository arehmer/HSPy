"""
Distortion models.

RadialModel: rotationally symmetric mapping from off-axis angle psi to image
radius r, as an odd polynomial
    r(psi) = a1 * psi + a3 * psi^3 + a5 * psi^5 + ...
with psi in radians and r in mm.
"""

import numpy as np


class RadialModel:

    def __init__(self, coef):
        """coef: coefficients a1, a3, a5, ... (mm per rad^k)"""
        self.coef = np.asarray(coef, dtype=float)

    def __repr__(self):
        return f'RadialModel(coef={self.coef})'

    @staticmethod
    def basis(psi, n_terms):
        """Odd powers psi^1, psi^3, ... (psi in degrees) as columns."""
        t = np.radians(np.asarray(psi, dtype=float))
        return t[:, None] ** (2 * np.arange(n_terms) + 1)

    def r(self, psi):
        """Image radius in mm for off-axis angles psi in degrees."""
        return self.basis(np.atleast_1d(psi), len(self.coef)) @ self.coef

    @classmethod
    def fit(cls, psi, r, n_terms=4):
        """Least-squares fit to off-axis angles (deg) and image radii (mm)."""
        coef, *_ = np.linalg.lstsq(cls.basis(psi, n_terms), np.asarray(r, dtype=float),
                                   rcond=None)
        return cls(coef)

    @classmethod
    def from_grid_distortion_data(cls, gdd, n_terms=4):
        """Fit to the real image radii of GridDistortionData (origin = optical axis)."""
        return cls.fit(gdd.psi, np.hypot(gdd.real[:, 0], gdd.real[:, 1]), n_terms)

    def real_at(self, field):
        """Image point (mm) of field angles (N, 2) in degrees."""
        t = np.tan(np.radians(np.asarray(field, dtype=float)))
        psi = np.degrees(np.arctan(np.hypot(t[:, 0], t[:, 1])))
        az = np.arctan2(t[:, 1], t[:, 0])
        r = self.r(psi)
        return np.column_stack([r * np.cos(az), r * np.sin(az)])

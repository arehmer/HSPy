"""
Comparison of measured grid distortion data with reference data (e.g. Zemax).

For every measured point (one per pixel) the reference is evaluated at the same
direction:
    predicted      = f_ref * tan(field_measured)
    real_reference = reference.real_at(predicted)
    delta          = real_measured - real_reference
delta is the difference of the forward distortion vectors, D_meas - D_ref; it
does not depend on f. Points outside the coverage of the reference grid get NaN
and are left out of all statistics.

delta is split into a radial component (along the line from the optical axis to
the reference image point) and a tangential component (perpendicular to it,
positive counter-clockwise).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .grid import predicted_from_field


class DistortionComparison:

    def __init__(self, reference, measured, pixpitch):
        """
        reference : regular GridDistortionData with a focal length (Zemax)
        measured  : GridDistortionData in the 'sensor' frame
        pixpitch  : pixel pitch in mm, used to express the results in pixels
        """
        if not reference.is_regular or reference.f is None:
            raise ValueError('reference needs to be regular data with a focal length!')
        if measured.frame != 'sensor':
            raise ValueError("measured needs to be in the 'sensor' frame (aligned)!")

        self.reference = reference
        self.measured = measured
        self.pixpitch = pixpitch

        self.theta = measured.theta
        self.predicted = predicted_from_field(measured.field, reference.f)
        self.real_measured = measured.real
        self.real_reference = reference.real_at(self.predicted)
        self.inside = np.all(np.isfinite(self.real_reference), axis=1)

        # Difference in pixels and its radial / tangential components
        self.delta = (self.real_measured - self.real_reference) / pixpitch
        r = np.linalg.norm(self.real_reference, axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            e_r = self.real_reference / r[:, None]
        self.delta_radial = np.sum(self.delta * e_r, axis=1)
        self.delta_tangential = self.delta[:, 1] * e_r[:, 0] - self.delta[:, 0] * e_r[:, 1]

    def scale(self):
        """
        Scale factor s of the best fit delta_radial ~ (s - 1) * r_reference.
        s != 1 means a scale error: pixel pitch or focal length differ.
        """
        m = self.inside & np.isfinite(self.delta_radial)
        r = np.linalg.norm(self.real_reference[m], axis=1)
        return 1 + np.sum(self.delta_radial[m] * self.pixpitch * r) / np.sum(r ** 2)

    def summary(self):
        """Statistics of the difference inside the coverage (pixels)."""
        m = self.inside
        rms = lambda a: float(np.sqrt(np.nanmean(a[m] ** 2)))
        return {'n_points': len(self.inside),
                'n_inside': int(m.sum()),
                'rms': float(np.sqrt(np.nanmean(np.sum(self.delta[m] ** 2, axis=1)))),
                'rms_radial': rms(self.delta_radial),
                'rms_tangential': rms(self.delta_tangential),
                'max': float(np.nanmax(np.linalg.norm(self.delta[m], axis=1))),
                'scale': float(self.scale())}

    def radial_profile(self, bins=10):
        """
        Mean and standard deviation of the radial and tangential difference
        (pixels) in rings of constant off-axis angle theta.
        """
        m = self.inside
        df = pd.DataFrame({'theta': self.theta[m],
                           'radial': self.delta_radial[m],
                           'tangential': self.delta_tangential[m]})
        df['ring'] = pd.cut(df['theta'], bins)
        return df.groupby('ring', observed=True).agg(
            n=('theta', 'size'),
            radial_mean=('radial', 'mean'), radial_std=('radial', 'std'),
            tangential_mean=('tangential', 'mean'), tangential_std=('tangential', 'std'))

    # ------------------------------------------------------------------ #
    # Plots
    # ------------------------------------------------------------------ #
    def plot_quiver(self, ax=None, scale=None):
        """Difference vectors (pixels) at the measured image points (pixels)."""
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        m = self.inside
        xy = self.real_measured / self.pixpitch
        ax.scatter(xy[~m, 0], xy[~m, 1], s=4, color='lightgrey',
                   label='outside reference coverage')
        q = ax.quiver(xy[m, 0], xy[m, 1], self.delta[m, 0], self.delta[m, 1],
                      np.linalg.norm(self.delta[m], axis=1),
                      angles='xy', scale_units='xy', scale=scale, cmap='viridis')
        plt.colorbar(q, ax=ax, label='|measured - reference| (px)')
        ax.set_xlabel('x (px)')
        ax.set_ylabel('y (px)')
        ax.set_aspect('equal')
        ax.legend(loc='upper right')
        ax.set_title('Measured minus reference image point')
        return ax

    def plot_radial(self):
        """Image radius over theta for both data sets, and the difference."""
        fig, (ax0, ax1) = plt.subplots(2, 1, sharex=True, figsize=(8, 8))
        m = self.inside
        ref = self.reference
        ax0.plot(ref.theta, np.linalg.norm(ref.real, axis=1) / self.pixpitch, '.',
                 ms=1, color='grey', label='reference')
        ax0.plot(self.theta, np.linalg.norm(self.real_measured, axis=1) / self.pixpitch,
                 '.', ms=4, label='measured')
        ax0.set_ylabel('image radius (px)')
        ax0.grid(True)
        ax0.legend()

        ax1.plot(self.theta[m], self.delta_radial[m], '.', ms=4, label='radial')
        ax1.plot(self.theta[m], self.delta_tangential[m], '.', ms=4, label='tangential')
        ax1.set_xlabel(r'off-axis angle $\theta$ (deg)')
        ax1.set_ylabel('measured - reference (px)')
        ax1.grid(True)
        ax1.legend()
        fig.suptitle('Radial mapping')
        return fig

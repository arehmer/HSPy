"""
Comparison of measured grid distortion data with reference data (e.g. Zemax).

For every measured point (one per pixel) the reference is evaluated at the same
direction:
    real_reference = reference.real_at(field_measured)
    delta          = real_measured - real_reference
No focal length is involved. Points outside the coverage of the reference grid get NaN
and are left out of all statistics.

delta is split into a radial component (along the line from the optical axis to
the reference image point) and a tangential component (perpendicular to it,
positive counter-clockwise).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class DistortionComparison:

    def __init__(self, reference, measured, pixpitch):
        """
        reference : GridDistortionData on a regular grid of field angles (Zemax)
        measured  : GridDistortionData with field_coordinates 'sensor'
        pixpitch  : pixel pitch in mm, used to express the results in pixels
        """
        if measured.field_coordinates != 'sensor':
            raise ValueError("measured needs field_coordinates='sensor' (aligned)!")

        # Keep reference, measured and pixpitch for the later methods and plots
        self.reference = reference
        self.measured = measured
        self.pixpitch = pixpitch
        
        # angle between the line of sight and the optical axis, used to plot
        # results in (radial_profile, plot_radial)
        self.psi = measured.psi

        # Real (distorted) image points from the measurement
        self.real_measured = measured.real
        # Real (distorted) image points from the reference obtained via interpolation at the measured field angles
        self.real_reference = reference.real_at(measured.field)

        # Coverage Mask, True where Zemax has data for this direction
        self.coverage_mask = np.all(np.isfinite(self.real_reference), axis=1)  # shape (N,)

        # Difference in pixels and its radial / tangential components
        self.delta = (self.real_measured - self.real_reference) / pixpitch

        # Radial unit vector
        # e_r: unit vector from the optical axis to the Zemax image point.
        r = np.linalg.norm(self.real_reference, axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            e_r = self.real_reference / r[:, None]
        # Split the difference into radial and tangential components. The tangential component is positive counter-clockwise.
        self.delta_radial = np.sum(self.delta * e_r, axis=1)
        self.delta_tangential = self.delta[:, 1] * e_r[:, 0] - self.delta[:, 0] * e_r[:, 1]

    def summary(self):
        """Statistics of the difference inside the coverage (pixels)."""
        m = self.coverage_mask
        rms = lambda a: float(np.sqrt(np.nanmean(a[m] ** 2)))
        return {'n_measured': len(self.coverage_mask),
                'n_compared': int(m.sum()),
                '|difference vector| (RMS)': float(np.sqrt(np.nanmean(np.sum(self.delta[m] ** 2, axis=1)))),
                '|difference vector|_radial (RMS)': rms(self.delta_radial),
                '|difference vector|_tangential (RMS)': rms(self.delta_tangential),
                'max(difference vector)': float(np.nanmax(np.linalg.norm(self.delta[m], axis=1)))}

    def radial_profile(self, bins=10):
        """
        Mean and standard deviation of the radial and tangential difference
        (pixels) in rings of constant off-axis angle psi.
        """
        # Mask for adressing only the points inside the Zemax coverage
        m = self.coverage_mask
        # Create a DataFrame with the relevant data and group by rings of psi
        df = pd.DataFrame({'psi': self.psi[m],                              # the pixel's off-axis angle in degrees
                           'delta_radial': self.delta_radial[m],            # radial difference, measured − Zemax, in px
                           'delta_tangential': self.delta_tangential[m]})   # tangential difference in px
        
        # assign each pixel to a ψ interval
        df['offset-angle psi'] = pd.cut(df['psi'], bins)

        # put all pixels with the same interval into one group. 'agg' computes 
        # one value per group and column
        return df.groupby('offset-angle psi', observed=True).agg(
            n=('psi', 'size'),
            delta_radial_avg=('delta_radial', 'mean'), delta_radial_std=('delta_radial', 'std'),
            delta_tangential_avg=('delta_tangential', 'mean'), delta_tangential_std=('delta_tangential', 'std'))

    # ------------------------------------------------------------------ #
    # Plots
    # ------------------------------------------------------------------ #
    def plot_quiver(self, ax=None, scale=None):
        """Difference vectors (pixels) at the measured image points (pixels)."""
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        m = self.coverage_mask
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
        ax.set_title('Measured - reference (Zemax) distortion vectors')
        return ax

    def plot_radial(self):
        """Image radius over psi for both data sets, and the difference."""
        fig, (ax0, ax1) = plt.subplots(2, 1, sharex=True, figsize=(8, 8))
        m = self.coverage_mask
        ref = self.reference
        ax0.plot(ref.psi, np.linalg.norm(ref.real, axis=1) / self.pixpitch, '.',
                 ms=1, color='grey', label='reference (Zemax)')
        ax0.plot(self.psi, np.linalg.norm(self.real_measured, axis=1) / self.pixpitch,
                 '.', ms=4, label='measured')
        ax0.set_ylabel('image radius (px)')
        ax0.grid(True)
        ax0.legend()

        ax1.plot(self.psi[m], self.delta_radial[m], '.', ms=4, label='radial')
        ax1.plot(self.psi[m], self.delta_tangential[m], '.', ms=4, label='tangential')
        ax1.set_xlabel(r'off-axis angle $\psi$ (deg)')
        ax1.set_ylabel('measured - reference (px)')
        ax1.grid(True)
        ax1.legend()
        fig.suptitle('Radial mapping')
        return fig

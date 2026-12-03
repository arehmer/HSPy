"""
GridDistortionData: the data type that is passed around in the distortion
workflow.

It holds Zemax-style grid distortion data, i.e. pairs of
    direction (field angles)  <->  image point on the sensor (Real X, Y)
together with the ideal pinhole image of the direction (Predicted X, Y).

Conventions (identical to Zemax' Grid Distortion listing):
    field    : (N, 2) field angles X-Field, Y-Field in degrees. The direction
               of a field point is proportional to (tan X-Field, tan Y-Field, 1).
    real     : (N, 2) image point in mm. Origin on the optical axis, x along
               the columns of the array, y pointing up (= -row direction).
    f        : focal length in mm that defines the ideal image:
               predicted = f * tan(field)
    field_coordinates : coordinate system of the directions (field).
               'sensor' if the directions are given in the sensor frame (Zemax
               convention: direction and image point have the same azimuth),
               'stage' for measured directions not yet aligned to the sensor.

Data from Zemax lie on a regular grid in predicted coordinates. Measured data
(one point per pixel) are scattered in predicted coordinates.
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator


def predicted_from_field(field, f):
    """Ideal (distortion-free) image point in mm: f * tan(field)."""
    return f * np.tan(np.radians(field))


class GridDistortionData:

    def __init__(self, field, real, f=None, predicted=None,
                 field_coordinates='sensor',
                 extra=None, meta=None):
        """
        field     : (N, 2) X-Field, Y-Field in degrees
        real      : (N, 2) Real X, Real Y in mm
        f         : focal length in mm defining the ideal image, or None
        predicted : (N, 2) Predicted X, Y in mm as given by the source. If
                    None, it is computed as f * tan(field).
        field_coordinates : 'sensor' or 'stage'
        extra     : DataFrame with N rows of additional per-point columns
                    (e.g. Zemax' i, j or a measured pixel's row, col)
        meta      : dict with information about the source
        """
        field = np.asarray(field, dtype=float)
        real = np.asarray(real, dtype=float)

        if field.ndim != 2 or field.shape[1] != 2:
            raise ValueError('field needs to have shape (N, 2)!')
        if real.shape != field.shape:
            raise ValueError('real needs to have the same shape as field!')
        if predicted is not None:
            predicted = np.asarray(predicted, dtype=float)
            if predicted.shape != field.shape:
                raise ValueError('predicted needs to have the same shape as field!')
        if field_coordinates not in ('sensor', 'stage'):
            raise ValueError("field_coordinates needs to be 'sensor' or 'stage'!")
        if extra is not None and len(extra) != len(field):
            raise ValueError('extra needs to have one row per point!')

        self.field = field
        self.real = real
        self.f = f
        self._predicted = predicted
        self.field_coordinates = field_coordinates
        self.extra = None if extra is None else extra.reset_index(drop=True)
        self.meta = {} if meta is None else dict(meta)

    def __len__(self):
        return len(self.field)

    def __repr__(self):
        kind = 'regular' if self.is_regular else 'scattered'
        return (f'GridDistortionData({len(self)} points, {kind}, '
                f'field_coordinates={self.field_coordinates!r}, f={self.f}), '
                f'field range X={self.field[:, 0].min():.1f}..{self.field[:, 0].max():.1f} deg, '
                f'field range Y={self.field[:, 1].min():.1f}..{self.field[:, 1].max():.1f} deg')

    # ------------------------------------------------------------------ #
    # Derived quantities
    # ------------------------------------------------------------------ #
    @property
    def predicted(self):
        """Ideal image point in mm (as given by the source or f * tan(field))."""
        if self._predicted is not None:
            return self._predicted
        if self.f is None:
            raise ValueError('predicted needs a focal length f!')
        return predicted_from_field(self.field, self.f)

    @property
    def distortion(self):
        """Forward distortion vector Real - Predicted in mm."""
        return self.real - self.predicted

    @property
    def psi(self):
        """Off-axis angle of every direction in degrees (= Zemax' R-Field)."""
        t = np.tan(np.radians(self.field))
        return np.degrees(np.arctan(np.hypot(t[:, 0], t[:, 1])))

    @property
    def directions(self):
        """Unit direction vectors (N, 3)."""
        t = np.tan(np.radians(self.field))
        s = np.column_stack([t, np.ones(len(t))])
        return s / np.linalg.norm(s, axis=1, keepdims=True)

    @property
    def is_regular(self):
        """True if the points form a full rectangular grid in predicted coordinates."""
        try:
            p = self.predicted
        except ValueError:
            return False
        nx = len(np.unique(p[:, 0]))
        ny = len(np.unique(p[:, 1]))
        n_unique = len(np.unique(p, axis=0))
        return nx * ny == len(p) == n_unique

    # ------------------------------------------------------------------ #
    # Construction from directions
    # ------------------------------------------------------------------ #
    @classmethod
    def from_directions(cls, directions, real, f=None, field_coordinates='sensor',
                        extra=None, meta=None):
        """
        Create from unit direction vectors (N, 3) with positive z component.
        """
        s = np.asarray(directions, dtype=float)
        if np.any(s[:, 2] <= 0):
            raise ValueError('Directions need a positive z component (< 90 deg off-axis)!')
        field = np.degrees(np.column_stack([np.arctan2(s[:, 0], s[:, 2]),
                                            np.arctan2(s[:, 1], s[:, 2])]))
        return cls(field, real, f=f, field_coordinates=field_coordinates,
                   extra=extra, meta=meta)

    # ------------------------------------------------------------------ #
    # Interpolation
    # ------------------------------------------------------------------ #
    def real_at(self, field_query):
        """
        Real image point (mm) at arbitrary field angles (M, 2) in degrees.

        Bilinear interpolation of Real X, Y on the regular grid of
        tan(X-Field), tan(Y-Field); only available for data on such a grid
        (e.g. from Zemax). No focal length is needed: the ideal part
        f * tan(field) of Real is linear in these coordinates and is
        reproduced exactly. Points outside the grid give NaN, so this also
        restricts any comparison to the coverage of the grid.
        """
        t = np.tan(np.radians(self.field))
        x_grid = np.unique(t[:, 0])
        y_grid = np.unique(t[:, 1])
        if not len(x_grid) * len(y_grid) == len(t) == len(np.unique(t, axis=0)):
            raise ValueError('real_at() needs data on a regular grid of field angles '
                             '(e.g. from Zemax)!')

        # Sort by y first and x second so reshape gives arrays [y, x]
        order = np.lexsort((t[:, 0], t[:, 1]))
        real = self.real[order]
        real_x = real[:, 0].reshape(len(y_grid), len(x_grid))
        real_y = real[:, 1].reshape(len(y_grid), len(x_grid))

        q = np.tan(np.radians(np.asarray(field_query, dtype=float)))
        pts = np.column_stack([q[:, 1], q[:, 0]])
        kw = dict(method='linear', bounds_error=False, fill_value=np.nan)
        return np.column_stack([RegularGridInterpolator((y_grid, x_grid), real_x, **kw)(pts),
                                RegularGridInterpolator((y_grid, x_grid), real_y, **kw)(pts)])

    # ------------------------------------------------------------------ #
    # Conversion
    # ------------------------------------------------------------------ #
    def to_dataframe(self):
        """
        DataFrame with Zemax' column names (without the Distortion column),
        as used by HTPA_Undistorter. Columns of extra are appended.
        """
        df = pd.DataFrame({'X-Field': self.field[:, 0],
                           'Y-Field': self.field[:, 1],
                           'R-Field': self.psi,
                           'Predicted X': self.predicted[:, 0],
                           'Predicted Y': self.predicted[:, 1],
                           'Real X': self.real[:, 0],
                           'Real Y': self.real[:, 1]})
        if self.extra is not None:
            df = pd.concat([self.extra, df], axis=1)
        return df

    # ------------------------------------------------------------------ #
    # Plotting
    # ------------------------------------------------------------------ #
    def plot(self, w=None, h=None, pixpitch=None, ax=None):
        """
        Plot predicted (undistorted) and real (distorted) points. If w, h and
        pixpitch are given, the extent of the array is drawn as well.
        """
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        tab10 = plt.get_cmap('tab10')

        ax.scatter(self.predicted[:, 0], self.predicted[:, 1],
                   marker='o', edgecolors=tab10(0), facecolors='none',
                   label='Predicted')
        ax.scatter(self.real[:, 0], self.real[:, 1],
                   marker='x', color=tab10(1), label='Real')

        if None not in (w, h, pixpitch):
            tp_array = matplotlib.patches.Rectangle((-w / 2 * pixpitch, -h / 2 * pixpitch),
                                                    w * pixpitch, h * pixpitch,
                                                    lw=2, ls='--', fc='none',
                                                    ec=tab10(3), label='Thermopile Array')
            ax.add_patch(tp_array)

        ax.set_xlabel('$X$ (in mm)')
        ax.set_ylabel('$Y$ (in mm)')
        ax.set_aspect('equal')
        ax.grid(True)
        ax.legend()
        ax.set_title('Undistorted (predicted) vs. distorted (real) points')

        return ax

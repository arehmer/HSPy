# -*- coding: utf-8 -*-
"""
Compare the distortion measured with the Polartester with the Zemax Grid
Distortion of the same lens, using hspy.cv.distortion.

The paths below are placeholders: replace them with your own Zemax Grid
Distortion export and Polartester measurement, and set the array size and
pixel pitch of your sensor.
"""
# %%
import matplotlib.pyplot as plt
from pathlib import Path

from hspy.cv import HTPA_Undistorter
from hspy.cv.distortion import (DistortionComparison,
                                read_zemax_grid_distortion,
                                read_polartester_measurement_data)

plt.close('all')

# %% Sensor and data (placeholders, replace with your own)
w = 32              # pixel
h = 32              # pixel
pixel_pitch = 0.09  # mm

zemax_path = Path('C:/Users/Rehmer/Documents/Projekte/CameraCalibrationPolartester/Zemax/data/HTPA32x32d_L1k7_0k8_HiS/GridDistortion_100x100_HTPA32x32d_L1k7_0k8_HiS_Fieldsize140.txt')
polartester_path = Path('C:/Users/Rehmer/Documents/Projekte/CameraCalibrationPolartester/Polartester/32x32d/L1k7/32x32dL1k7_6TE_Xe_NeuePCB.TXT')

# %% Read the Zemax Grid Distortion (reference)
zemax_data = read_zemax_grid_distortion(zemax_path)
print(zemax_data)
zemax_data.plot(w, h, pixel_pitch)

# %% Read the Polartester measurement
# Computes the line of sight of every pixel and fits the in-plane rotation and
# the principal point. The image points of the result are relative to the
# fitted principal point.
measured = read_polartester_measurement_data(polartester_path, w, h, pixel_pitch)
print(measured)

a = measured.meta['alignment']
print(f'Rotation                           : {a.phi0:.3f} +- {a.phi0_std:.3f} deg')
print(f'Principal point                    : ({a.cx / pixel_pitch:+.3f}, {a.cy / pixel_pitch:+.3f}) px '
      'relative to the array centre')
print(f'Distortion Model Fit (RMS)         : {a.rms / pixel_pitch:.3f} px')

# %% Compare measured and simulated distortion (inside the Zemax coverage)
comparison = DistortionComparison(zemax_data, measured, pixel_pitch)

#%%
for k, v in comparison.summary().items():
    print(f'{k:15s} {v}')
#%%
print(comparison.radial_profile(6).round(3).to_string())
# %%
comparison.plot_quiver()
#%%
comparison.plot_radial()

# %% Undistortion maps from the Zemax Grid Distortion
undistorter = HTPA_Undistorter(w, h, pixel_pitch)
undistorter.set_GridDistortionData(zemax_data)
map_x, map_y = undistorter.estimate_mapping()

# %%

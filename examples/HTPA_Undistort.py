# -*- coding: utf-8 -*-
"""
Created on Mon Nov  3 15:32:37 2025

@author: rehmer
"""

# %%
import numpy as np
import matplotlib.pyplot as plt

from  hspy.cv import HTPA_Undistorter
from pathlib import Path

plt.close('all')

# %% Load and plot an image to undistort
img_dist_path = Path.cwd() / 'data_samples' / 'HTPA160x120_L3k95_KitchenFrame.npz'
img_dist = np.load(img_dist_path)['arr_0']

vmin = img_dist.min()
vmax = img_dist.max()  

fig = plt.figure()
ax = fig.add_subplot(111)
fig.suptitle('Distorted Image')
ax.imshow(img_dist,
          vmin=vmin,
          vmax=vmax)

ax.set_axis_off()

#%% Init HTPA_Undistort
pixel_pitch = 0.045  # mm
w = 160              # pixel
h = 120              # pixel
undistorter = HTPA_Undistorter(w,h,pixel_pitch)

# %% Provide path to grid distortion data
GridDistortionData_path = Path.cwd() / 'data_samples' / 'GridDistortion_HTPA160x120d_L3k95_0k85_UHiS_Fieldsize140.txt' 
undistorter.import_GridDistortionData(GridDistortionData_path)

# %% Estimate mapping to invert distortion
map_x, map_y = undistorter.estimate_mapping()

# %% Apply mapping
img_undist = undistorter.apply_mapping(img_dist, map_x, map_y)

#%% Plot undistorted image
vmin = img_dist.min()
vmax = img_dist.max()  

fig = plt.figure()
ax = fig.add_subplot(111)
fig.suptitle('Undistorted Image')
ax.imshow(img_undist,
          vmin=vmin,
          vmax=vmax,)

ax.set_axis_off()

# %%

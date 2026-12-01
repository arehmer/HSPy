import numpy as np
import pandas as pd
import cv2
import matplotlib
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from pathlib import Path

from .distortion.grid import GridDistortionData

class HTPA_Undistorter:
    
    def __init__(self, w, h, pixpitch):
        
        self.w = w
        self.h = h
        self.pixpitch = pixpitch
        self.GridDistortion = None
        
    @property
    def pixpitch(self):
        return self._pixpitch
    @pixpitch.setter
    def pixpitch(self,pixpitch:float):
        self._pixpitch = pixpitch
        print(f'Pixel pitch set to {pixpitch} mm.')
        
    @property
    def w(self):
        return self._w
    @w.setter
    def w(self,w):
        self._w = w
        print(f'Width of thermopile array: {w} pixel.')
    @property
    def h(self):
        return self._h    
    @h.setter
    def h(self,h):
        self._h = h
        print(f'Height of thermopile array: {h} pixel.')


    @property
    def GridDistortion(self):
        return self._GridDistortion
    @GridDistortion.setter
    def GridDistortion(self,GridDistortion:pd.DataFrame):
        self._GridDistortion = GridDistortion
        
    def set_GridDistortionData(self, gdd: GridDistortionData):
        """
        Use GridDistortionData (e.g. from read_zemax_grid_distortion) for
        estimate_mapping(). The data need to lie on a regular grid.
        """
        if not isinstance(gdd, GridDistortionData):
            raise TypeError('gdd needs to be a GridDistortionData object!')
        if not gdd.is_regular:
            raise ValueError('estimate_mapping() needs grid distortion data on a regular grid!')

        self.GridDistortion = gdd.to_dataframe()

    def import_GridDistortionData(self,
                                  GridDistortionData_txt : Path):
        """
        Legacy: not part of the current workflow anymore. Use
        hspy.cv.distortion.read_zemax_grid_distortion() and
        set_GridDistortionData() instead.
        """

        if not isinstance(GridDistortionData_txt,Path):
            raise TypeError('GridDistortionData_txt needs to be a Path object!')
        
        
        # Import txt file
        GridDistortionData = pd.read_csv(GridDistortionData_txt,
                                         encoding = 'utf-16-le',
                                         skiprows=12,
                                         delimiter='\t')
                                         
        # Delete NaN rows which stem from Zemax' footer
        GridDistortionData = GridDistortionData.loc[~GridDistortionData.isna().any(axis=1)]
        
        # Delete unnecessary blanks from columns headers
        columns_stripped = []
        for col in GridDistortionData.columns:
            columns_stripped.append(col.strip())
        
        GridDistortionData.columns = columns_stripped
        
        # Check if all expsected columns exist
        expected_columns = ['i', 'j', 'X-Field', 'Y-Field', 'R-Field',
                            'Predicted X', 'Predicted Y', 'Real X', 'Real Y',
                            'Distortion']
        
        for col in expected_columns:
            if not col in GridDistortionData.columns:
                raise ValueError(f'Column {col} missing in GridDistortionData!')

        # Delete the Distortion column because that % sign is unnecessary trouble
        GridDistortionData = GridDistortionData.drop(columns = ['Distortion'])

        # Convert to proper data types
        dtypes = {'i':int,
                  'j':int,
                  'X-Field':float,
                  'Y-Field':float,
                  'R-Field':float,
                  'Predicted X':float,
                  'Predicted Y':float,
                  'Real X':float,
                  'Real Y':float}
        
        GridDistortionData  = GridDistortionData.astype(dtypes)
        
        # If everything is fine, assign imported data to attribute        
        self.GridDistortion = GridDistortionData
        
        # Plot the grid distortion data as well
        self.plot_GridDistortionData()
        
    def plot_GridDistortionData(self):
        """
        Legacy: not part of the current workflow anymore. Use
        GridDistortionData.plot() instead.
        """

        data = self.GridDistortion

        # Get colormap
        tab10 = plt.get_cmap('tab10')
        
        # Get first two colors
        c0 = tab10(0)   # blue
        c1 = tab10(1)   # orange
        c3 = tab10(3)   # red
        
        # Create figure
        fig, ax = plt.subplots(1,1,figsize = (10,6))
        
        # Plot ideal/undistorted pixel positions
        data.plot.scatter(x = 'Predicted X',
                          y = 'Predicted Y',
                          ax = ax,
                          grid = True,
                          marker = 'o',
                          edgecolors = c0,
                          facecolors = 'none',
                          c='none')

        # Plot distorted pixel positions        
        data.plot.scatter(x = 'Real X',
                          y = 'Real Y',
                          ax = ax,
                          grid = True,
                          marker = 'x',
                          color=c1)
        
        # Plot dimension of thermopile array as rectangle
        w_tp = self.w * self.pixpitch
        h_tp = self.h * self.pixpitch
        
        xtl = -self.w/2 * self.pixpitch
        ytl = -self.h/2 * self.pixpitch
        
        tp_array = matplotlib.patches.Rectangle((xtl,ytl),
                                                w_tp,
                                                h_tp,
                                                lw = 2,
                                                ls = '--',
                                                fc = 'none',
                                                ec = c3)
        
        ax.add_patch(tp_array)
        
        
        # Axis labels
        ax.set_xlabel('$X$ (in mm)')
        ax.set_ylabel('$Y$ (in mm)')
        
        # Legend
        ax.legend(['Predicted', 'Real', 'Thermopile Array'])
        
        # Title
        ax.set_title('Undistorted (predicted) vs. distorted (real) pixel locations and spatial extent of thermopile array')
        
        
        return ax
        
    def estimate_mapping(self):
        """
        Estimate mapping for OpenCVs remap() function from GridDistortionData
        """
        
        if self.GridDistortion is not None:
            data = self.GridDistortion.copy()
        else:
            raise Exception('Import Distortion data first.')
        
        # Get attributes for convenience
        pixpitch = self.pixpitch
        
        
        # Sort by y coordinate first and x coordinate second so reshape can be 
        # applied
        data = data.sort_values(by = ['j','i'],
                                ascending = [True,True])
                
        # Calculate the difference between Real (distorted) and Predicted 
        # (ideal, undistorted)
        # data['dx'] = data['Real X']  - data['Predicted X']
        # data['dy'] = data['Real Y']  - data['Predicted Y']
        data['dx'] = data['Real X']- data['Predicted X']
        data['dy'] = data['Real Y']- data['Predicted Y']
        
        # Create a rectangular grid for the distortion in x and y 
        # direction separately
        
        # Take as coordinates of the grid the predicted coordinates (questionable)
        x_grid = data['Predicted X'].unique()
        y_grid = data['Predicted Y'].unique()
        
        # Get Real X, Y as arrays
        dx = data['dx'].values.reshape((len(y_grid),len(x_grid))).astype(np.float32)
        dy = data['dy'].values.reshape((len(y_grid),len(x_grid))).astype(np.float32)
        
                
        # Create a bilinear grid interpolator object for the x and y distortion 
        # fields
        interp_x = RegularGridInterpolator((y_grid, x_grid),          # note order: (y-axis, x-axis) because D is [y, x]
                                           dx,
                                           method="linear",   # bilinear on a rectilinear grid
                                           bounds_error=False,
                                           fill_value=np.nan
                                        )
        
        interp_y = RegularGridInterpolator((y_grid, x_grid),          # note order: (y-axis, x-axis) because D is [y, x]
                                           dy,
                                           method="linear",   # bilinear on a rectilinear grid
                                           bounds_error=False,
                                           fill_value=np.nan
                                        )
        
        # Create coordinates (mm) of the pixel centres of the undistorted image.
        # The grid is symmetric about the optical axis, i.e. the pixel centres
        # lie at +-P/2, +-3P/2, ...
        x_tp_pos = np.arange(pixpitch/2, x_grid.max(), pixpitch)
        y_tp_pos = np.arange(pixpitch/2, y_grid.max(), pixpitch)

        x_tp = np.hstack([-np.flip(x_tp_pos),x_tp_pos])
        # Descending, so that row 0 is the upper image edge (OpenCV's y-axis
        # points down, Zemax' y-axis points up)
        y_tp = np.hstack([np.flip(y_tp_pos),-y_tp_pos])
       
        X_tp, Y_tp = np.meshgrid(x_tp,y_tp)
        
        # Pass these query points to the grid interpolators
        dx_tp = interp_x(np.column_stack((Y_tp.flatten(),X_tp.flatten())))
        dy_tp = interp_y(np.column_stack((Y_tp.flatten(),X_tp.flatten())))
        
        # Reshape back
        dx_tp = dx_tp.reshape((len(y_tp),len(x_tp)))
        dy_tp = dy_tp.reshape((len(y_tp),len(x_tp)))
        
        # Distorted (real) location of every pixel of the undistorted image in
        # Zemax' coordinate system (mm)
        X_real = X_tp + dx_tp
        Y_real = Y_tp + dy_tp

        # Transform into OpenCVs coordinate sytem of the distorted image
        # (pixel centres at integer coordinates, y-axis pointing down) to
        # obtain map_x and map_y
        map_x = (X_real / pixpitch + (self.w - 1)/2).astype(np.float32)
        map_y = (-Y_real / pixpitch + (self.h - 1)/2).astype(np.float32)
            
        return map_x, map_y
    
    def apply_mapping(self,img_distorted, map_x, map_y, fill = 0.1) -> np.ndarray:
        """
        Apply mapping estimated from Zemax' GridDistortionData to distorted 
        image
        """
        
        if not map_x.shape == map_y.shape:
            raise ValueError('map_x and map_y need to have the same shape!')
        
        # map_x and map_y refer to the pixel grid of the distorted image, so
        # no padding is needed. Replicating the border keeps the cubic
        # interpolation valid up to the edge of the sensor.
        img_undist = cv2.remap(np.asarray(img_distorted, dtype=np.float64),
                               map_x,
                               map_y,
                               interpolation=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)

        # Pixels whose sampling location lies outside the sensor are invalid
        h_dist,w_dist = img_distorted.shape
        outside = ((map_x < -0.5) | (map_x > w_dist - 0.5) |
                   (map_y < -0.5) | (map_y > h_dist - 0.5))
        img_undist[outside] = np.nan

        return img_undist
    
    
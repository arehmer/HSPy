"""
Import of grid distortion data from various sources. Every reader returns a
GridDistortionData object.

    read_zemax_grid_distortion        : Zemax OpticStudio Grid Distortion listing
    read_polartester_measurement_data : Polartester point-source sweep (pan/roll)
"""

import io
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .grid import GridDistortionData
from .alignment import fit_alignment


# ====================================================================== #
# Zemax
# ====================================================================== #
def read_zemax_grid_distortion(path):
    """
    Read a Zemax Grid Distortion text listing (UTF-16).

    The focal length f (predicted = f * tan(field)) is taken from the ABCD
    matrix in the footer. As a sanity check it is compared with f estimated
    from the table itself.
    """
    path = Path(path)
    lines = path.read_text(encoding='utf-16').splitlines()

    # Table starts at the column header line "i  j  X-Field ..."
    header = next((k for k, ln in enumerate(lines) if ln.split()[:2] == ['i', 'j']), None)
    if header is None:
        raise ValueError(f'No grid distortion table found in {path}!')

    data = pd.read_csv(io.StringIO('\n'.join(lines[header:])), delimiter='\t')

    # Delete NaN rows which stem from Zemax' footer
    data = data.loc[~data.isna().any(axis=1)]

    # Delete unnecessary blanks from columns headers
    data.columns = [col.strip() for col in data.columns]

    expected_columns = ['i', 'j', 'X-Field', 'Y-Field', 'R-Field',
                        'Predicted X', 'Predicted Y', 'Real X', 'Real Y',
                        'Distortion']
    for col in expected_columns:
        if col not in data.columns:
            raise ValueError(f'Column {col} missing in {path}!')

    # The Distortion column (with % sign) is not needed
    data = data.drop(columns=['Distortion'])

    dtypes = {'i': int, 'j': int, 'X-Field': float, 'Y-Field': float,
              'R-Field': float, 'Predicted X': float, 'Predicted Y': float,
              'Real X': float, 'Real Y': float}
    data = data.astype(dtypes).reset_index(drop=True)

    field = data[['X-Field', 'Y-Field']].to_numpy()
    predicted = data[['Predicted X', 'Predicted Y']].to_numpy()
    real = data[['Real X', 'Real Y']].to_numpy()

    # Header and footer information
    text = '\n'.join(lines)
    meta = {'source': str(path)}
    m = re.search(r'Wavelength:\s*([-+.\dEe]+)', text)
    if m:
        meta['wavelength_um'] = float(m.group(1))
    abcd = dict(re.findall(r'^\s*([ABCD])\s*=\s*([-+.\dEe]+)', text, flags=re.M))
    if abcd:
        meta['abcd'] = {k: float(v) for k, v in abcd.items()}

    # Focal length from the ABCD matrix in the footer
    a, d = meta.get('abcd', {}).get('A'), meta.get('abcd', {}).get('D')
    if a is None or d is None:
        raise ValueError(f'No ABCD matrix (focal length) found in {path}!')
    if a != d:
        raise ValueError(f'ABCD matrix has A={a} != D={d}!')
    f = a

    # Sanity check: estimate f from predicted = f * tan(field) (least squares
    # over both axes) and compare it with the value from the file
    t = np.tan(np.radians(field))
    f_est = float(np.sum(predicted * t) / np.sum(t * t))
    if np.max(np.abs(predicted - f_est * t)) > 1e-3 * np.max(np.abs(predicted)):
        raise ValueError('Predicted coordinates are not f * tan(field)!')
    if abs(f_est - f) > 1e-3 * abs(f):
        raise ValueError(f'ABCD matrix (A={f}) does not match f={f_est:.5f} mm '
                         'estimated from the table!')

    return GridDistortionData(field, real, f=f, predicted=predicted,
                              field_coordinates='sensor', extra=data[['i', 'j']], meta=meta)


# ====================================================================== #
# Polartester
# ====================================================================== #
_CACHE_VERSION = 1


def read_polartester_measurement_data(path, w, h, pixpitch, *, roll_sign=1,
                                      rel_threshold=0.1, min_rel_peak=0.05,
                                      use_cache=True, n_terms=4):
    """
    Read a Polartester pan/roll scan and convert it to GridDistortionData.

    For every pixel the line of sight (centre of its response blob on the unit
    sphere) is determined. The pixel centre is the real image point, the line
    of sight its direction. The data are then aligned to the sensor frame
    (rotation about the optical axis and principal point, see
    alignment.fit_alignment); the AlignmentResult is stored in meta['alignment'].

    path          : .TXT file of the Polartester
    w, h          : number of columns and rows of the array
    pixpitch      : pixel pitch in mm
    roll_sign     : +1 or -1, direction of the roll angle relative to the array
    rel_threshold : samples below this fraction of a pixel's peak get weight 0
    min_rel_peak  : pixels whose peak is below this fraction of the largest
                    peak of all pixels are dropped (never see the source)
    use_cache     : store the parsed file as <name>_hspy_cache.npz next to it
    n_terms       : number of terms of the auxiliary radial model of the alignment

    The returned data have no focal length (f=None) yet; the ideal image
    depends on the reference they are compared with.
    """
    if roll_sign not in (1, -1):
        raise ValueError('roll_sign needs to be +1 or -1!')

    scan = _load_polartester_txt(Path(path), use_cache)
    npix = scan['cube'].shape[2]
    if npix != w * h:
        raise ValueError(f'File contains {npix} pixels per frame, expected {w} x {h}!')

    los = _line_of_sight(scan, rel_threshold, min_rel_peak)
    k = np.flatnonzero(los['ok'])

    # Direction of every pixel's line of sight in the stage frame
    psi = np.radians(los['pan'][k])
    phi = np.radians(roll_sign * los['roll'][k])
    s = np.column_stack([np.sin(psi) * np.cos(phi),
                         np.sin(psi) * np.sin(phi),
                         np.cos(psi)])

    # Pixel centres in mm: origin in the array centre, x along the columns,
    # y pointing up (row 0 is the upper edge), as in HTPA_Undistorter
    row, col = k // w, k % w
    real = np.column_stack([(col - (w - 1) / 2) * pixpitch,
                            ((h - 1) / 2 - row) * pixpitch])

    extra = pd.DataFrame({'pixel': k, 'row': row, 'col': col,
                          'pan': los['pan'][k], 'roll': los['roll'][k],
                          'peak': los['peak'][k], 'noise': los['noise'][k],
                          'snr': los['peak'][k] / los['noise'][k]})
    meta = {'source': str(path), 'w': w, 'h': h, 'pixpitch': pixpitch,
            'roll_sign': roll_sign, 'rel_threshold': rel_threshold,
            'min_rel_peak': min_rel_peak}

    stage = GridDistortionData.from_directions(s, real, field_coordinates='stage',
                                               extra=extra, meta=meta)
    aligned, _ = fit_alignment(stage, n_terms=n_terms)

    return aligned


def _load_polartester_txt(path, use_cache=True):
    """
    Parse the Polartester TXT file.

    File format:
        line 1 : "<n> ArrayType"
        line 2 : "<AnzX> AnzX"   number of roll steps (column 1)
        line 3 : "<AnzY> AnzY"   number of pan steps  (column 2)
        then one line per frame: <roll [deg]> <pan [deg]> <pixel values>

    Frames are assigned to the (pan, roll) grid by their angle values, not by
    reshaping: files may contain duplicated frames (e.g. at the start).
    Frames recorded at the final position after the scan serve as a noise
    record.

    Returns dict with pan (deg), roll (deg), cube [pan, roll, pixel] and
    tail [frame, pixel] (noise record).
    """
    cache = path.with_name(path.stem + '_hspy_cache.npz')
    if use_cache and cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        z = np.load(cache)
        if int(z['version']) == _CACHE_VERSION:
            return _build_cube({k: z[k] for k in z.files if k != 'version'})

    t0 = time.time()
    print(f'Parsing {path.name} ...')
    raw = path.read_bytes()
    # file mixes '\r\r\n' and '\n' line ends -> drop all CRs
    lines = raw.replace(b'\r', b'').split(b'\n')
    del raw

    data_start = 0
    for i, ln in enumerate(lines[:20]):
        parts = ln.split()
        if not (len(parts) == 2 and not parts[1].replace(b'.', b'').isdigit()):
            data_start = i
            break

    rows = [np.array(ln.split(), dtype=np.float32) for ln in lines[data_start:] if ln.strip()]
    del lines
    ncol = max(len(r) for r in rows)
    a = np.vstack([r for r in rows if len(r) == ncol])
    del rows

    col1, col2, frames = a[:, 0], a[:, 1], a[:, 2:]
    pan = np.unique(np.round(col2, 3)).astype(np.float64)
    roll = np.unique(np.round(col1, 3)).astype(np.float64)

    # Assign frames to grid cells by angle; repeated positions: last frame wins
    it = np.searchsorted(pan, np.round(col2, 3))
    ip = np.searchsorted(roll, np.round(col1, 3))
    grid_idx = np.full((len(pan), len(roll)), -1, dtype=np.int64)
    grid_idx[it, ip] = np.arange(len(col1))
    if (grid_idx < 0).any():
        print(f'Warning: {(grid_idx < 0).sum()} grid positions without a frame (filled with 0)')

    # Frames not on the grid, recorded at the final position -> noise record
    used = np.zeros(len(col1), bool)
    used[grid_idx[grid_idx >= 0]] = True
    unused = np.flatnonzero(~used)
    last = (it == it[-1]) & (ip == ip[-1])
    tail_idx = unused[last[unused]]

    out = dict(frames=frames, pan=pan, roll=roll, grid_idx=grid_idx, tail_idx=tail_idx)
    print(f'  {len(col1)} frames, grid {len(pan)} (pan) x {len(roll)} (roll), '
          f'{len(tail_idx)} frames in the noise record, {time.time() - t0:.1f} s')

    if use_cache:
        try:
            np.savez(cache, version=_CACHE_VERSION, **out)
        except OSError as e:
            print(f'  (could not write cache: {e})')

    return _build_cube(out)


def _build_cube(d):
    """Build the [pan, roll, pixel] cube and the noise record from the frames."""
    g = d['grid_idx']
    cube = d['frames'][np.clip(g, 0, None)]
    cube[g < 0] = 0
    return dict(pan=d['pan'], roll=d['roll'], cube=cube, tail=d['frames'][d['tail_idx']])


def _cell_solid_angles(pan, roll):
    """Solid angle (sr) represented by each (pan, roll) sample, shape [pan, roll]."""
    psi = np.radians(pan)
    dpsi = np.median(np.diff(psi))
    dph = np.radians(np.median(np.diff(roll)))
    lo = np.clip(psi - dpsi / 2, 0, None)
    hi = psi + dpsi / 2
    return (dph * (np.cos(lo) - np.cos(hi)))[:, None] * np.ones((1, len(roll)))


def _line_of_sight(scan, rel_threshold=0.1, min_rel_peak=0.05):
    """
    Background, peak and line of sight per pixel.

    background : median of the pixel over all grid frames
    peak       : largest background-subtracted sample
    line of sight: mean direction on the unit sphere, weighted with
               max(signal - rel_threshold * peak, 0) * solid angle of the sample
    ok         : peak above min_rel_peak * largest peak of all pixels
    """
    cube = scan['cube'].astype(np.float64)
    npix = cube.shape[2]
    bg = np.median(cube.reshape(-1, npix), axis=0)
    sig = cube - bg
    del cube
    peak = sig.reshape(-1, npix).max(0)

    psi = np.radians(scan['pan'])[:, None]
    ph = np.radians(scan['roll'])[None, :]
    ux = np.sin(psi) * np.cos(ph)
    uy = np.sin(psi) * np.sin(ph)
    uz = np.cos(psi) * np.ones_like(ph)

    w = np.clip(sig - rel_threshold * peak, 0, None)
    del sig
    w *= _cell_solid_angles(scan['pan'], scan['roll'])[..., None]
    wsum = w.sum((0, 1)) + 1e-30
    cx = np.einsum('ijk,ij->k', w, ux) / wsum
    cy = np.einsum('ijk,ij->k', w, uy) / wsum
    cz = np.einsum('ijk,ij->k', w, uz) / wsum
    n = np.sqrt(cx ** 2 + cy ** 2 + cz ** 2) + 1e-30
    pan_c = np.degrees(np.arccos(np.clip(cz / n, -1, 1)))
    roll_c = np.degrees(np.arctan2(cy, cx)) % 360

    tail = scan['tail']
    noise = tail.std(0) if tail.shape[0] > 10 else np.full(npix, np.nan)
    ok = peak > min_rel_peak * np.nanmax(peak)

    return dict(pan=pan_c, roll=roll_c, peak=peak, noise=noise, ok=ok)

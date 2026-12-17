"""
Reading a camera's calibration file (OpenCV YAML: intrinsicMatrix,
distortionCoefficients, R, T).

The matrices are read from the file's text here, not by cv2.FileStorage:
OpenCV 4.11.0 returns garbage for a whole number written without a decimal
point ("0", "1") in a matrix of doubles, which is how red's JARVIS export
writes the zeros and the one of the intrinsic matrix (4.8 to 4.10 read them
correctly). With such intrinsics every triangulated 3D label and every
reprojection is wrong, and HybridNet trains on nothing without any error.
"""

import re

import cv2
import numpy as np

_NUMBER = {'.inf': np.inf, '+.inf': np.inf, '-.inf': -np.inf, '.nan': np.nan}


def _matrix_from_text(text, node_name):
    match = re.search(
                r'^' + re.escape(node_name) + r'\s*:\s*!!opencv-matrix\s*\n'
                r'\s*rows\s*:\s*(\d+)\s*\n'
                r'\s*cols\s*:\s*(\d+)\s*\n'
                r'\s*dt\s*:\s*"?([a-z0-9]+)"?\s*\n'
                r'\s*data\s*:\s*\[(.*?)\]',
                text, flags = re.MULTILINE | re.DOTALL)
    if match is None:
        return None
    rows, cols = int(match.group(1)), int(match.group(2))
    if match.group(3) not in ('d', 'f'):
        return None
    tokens = [t.strip() for t in match.group(4).split(',') if t.strip()]
    if len(tokens) != rows * cols:
        return None
    try:
        values = [_NUMBER[t.lower()] if t.lower() in _NUMBER else float(t)
                    for t in tokens]
    except ValueError:
        return None
    return np.array(values, dtype = np.float64).reshape(rows, cols)


def read_calib_matrix(filepath, node_name):
    """The matrix node_name of a calibration file, as float64 (rows, cols)."""
    try:
        with open(filepath, 'r') as f:
            mat = _matrix_from_text(f.read(), node_name)
    except (OSError, UnicodeDecodeError):
        mat = None
    if mat is None:
        # not the YAML layout above (XML, JSON, another type): OpenCV's reader
        fs = cv2.FileStorage(filepath, cv2.FILE_STORAGE_READ)
        mat = fs.getNode(node_name).mat()
    if mat is None:
        raise ValueError(f'{filepath}: no matrix "{node_name}"')
    return mat


def check_intrinsics(intrinsic_matrix, filepath):
    """
    JARVIS keeps the intrinsic matrix transposed: [[fx, 0, 0], [s, fy, 0],
    [cx, cy, 1]]. Anything else in its last column is a file misread or one
    written the other way round, and nothing downstream would notice.
    """
    k = np.asarray(intrinsic_matrix, dtype = np.float64)
    ok = (k.shape == (3, 3) and np.all(np.isfinite(k))
                and abs(k[2, 2] - 1.0) < 1e-6
                and abs(k[0, 2]) < 1e-6 and abs(k[1, 2]) < 1e-6
                and k[0, 0] > 0 and k[1, 1] > 0)
    if not ok:
        raise ValueError(
                    f'{filepath}: the intrinsic matrix does not read as '
                    f'[[fx, 0, 0], [s, fy, 0], [cx, cy, 1]]:\n{k}')

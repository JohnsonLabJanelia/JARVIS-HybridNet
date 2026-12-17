"""The calibration reader gives the numbers that are in the files.

    python tests/check_calib_io.py CALIB_DIR [DATASET_ROOT ANNOTATIONS_JSON]

CALIB_DIR: a folder of camera calibration files (*.yaml), e.g. a dataset's
calib_params/<name>. For every matrix of every file, jarvis.utils.calib_io is
held against OpenCV's own reader on a copy of the file in which each whole
number has a decimal point (every OpenCV version reads that correctly), and
the intrinsic matrix must have JARVIS's form. It also says whether this
OpenCV's reader gets the file as it is right (4.11.0 does not, for red's
exports).

With DATASET_ROOT and an annotation file: the 3D points JARVIS triangulates
from the first frame-sets' 2D labels, reprojected, must land on those labels.
"""
import glob
import json
import os
import re
import sys
import tempfile

import cv2
import numpy as np

from jarvis.utils.calib_io import read_calib_matrix, check_intrinsics
from jarvis.dataset.utils import ReprojectionTool

NODES = ('intrinsicMatrix', 'distortionCoefficients', 'R', 'T')


def with_decimal_points(text):
    def fix(m):
        vals = [v.strip() for v in m.group(1).split(',')]
        return 'data: [ ' + ', '.join(
                    v if re.search(r'[.eE]', v) else v + '.' for v in vals) + ' ]'
    return re.sub(r'data\s*:\s*\[(.*?)\]', fix, text, flags = re.DOTALL)


def cv_read(path, node):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    return fs.getNode(node).mat()


files = sorted(glob.glob(os.path.join(sys.argv[1], '*.yaml')))
assert files, f'no calibration files in {sys.argv[1]}'
worst, cv_wrong = 0.0, 0
for path in files:
    text = open(path).read()
    with tempfile.NamedTemporaryFile('w', suffix = '.yaml', delete = False) as t:
        t.write(with_decimal_points(text))
    try:
        for node in NODES:
            ours = read_calib_matrix(path, node)
            ref = cv_read(t.name, node)
            assert ours.shape == ref.shape, (path, node, ours.shape, ref.shape)
            worst = max(worst, float(np.abs(ours - ref).max()))
            raw = cv_read(path, node)
            if raw is None or raw.shape != ref.shape or np.abs(raw - ref).max() > 1e-9:
                cv_wrong += 1
        check_intrinsics(read_calib_matrix(path, 'intrinsicMatrix'), path)
    finally:
        os.unlink(t.name)
ok = worst < 1e-12
print(f"{'ok ' if ok else 'NOT ok'} {len(files)} files, {len(NODES)} matrices each: the reader's largest "
      f"difference from the file's numbers {worst:.3g}")
print(f"    OpenCV {cv2.__version__}'s own reader on the files as they are: "
      f"{'right' if cv_wrong == 0 else f'WRONG for {cv_wrong} matrices'}")

if len(sys.argv) > 3:
    root, ann = sys.argv[2], json.load(open(sys.argv[3]))
    name = list(ann['calibrations'])[0]
    tool = ReprojectionTool(root, ann['calibrations'][name])
    per = {}
    for a in ann['annotations']:
        per.setdefault(a['image_id'], []).append(a)
    resid, spans = [], []
    for key in list(ann['framesets'])[:20]:
        frames = ann['framesets'][key]['frames']
        kps = [np.array(per[f][0]['keypoints']).reshape(-1, 3) if f in per else None for f in frames]
        n_joints = next(k.shape[0] for k in kps if k is not None)
        pts3d = []
        for j in range(n_joints):
            cams = [c for c, k in enumerate(kps) if k is not None and (k[j, 0] != 0 or k[j, 1] != 0)]
            if len(cams) < 2:
                continue
            p2d = np.zeros((len(frames), 2))
            for c in cams:
                p2d[c] = kps[c][j, :2]
            x = tool.reconstructPoint(p2d.transpose().copy(), cams)
            back = tool.reprojectPoint(x)
            resid += [float(np.linalg.norm(back[c] - kps[c][j, :2])) for c in cams]
            pts3d.append(x)
        if pts3d:
            pts3d = np.array(pts3d)
            spans.append(float(np.linalg.norm(pts3d.max(0) - pts3d.min(0))))
    resid = np.array(resid)
    ok3 = np.median(resid) < 3.0
    ok = ok and ok3
    print(f"{'ok ' if ok3 else 'NOT ok'} 20 frame-sets triangulated and reprojected: residual to the 2D labels "
          f"median {np.median(resid):.2f} px, 95% {np.percentile(resid, 95):.2f} px, worst {resid.max():.2f} px; "
          f"the animal's extent median {np.median(spans):.0f} (the calibration's units)")
sys.exit(0 if ok else 1)

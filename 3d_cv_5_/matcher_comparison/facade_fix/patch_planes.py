"""Estimate a physical surface from registered image tracks in annotated regions."""

import numpy as np
from door_registration import coordinates


def plane_patch(m, label, boxes, axis=None):
    s, r, t = coordinates(m, label)
    ids = set()
    for n, (x, y, X, Y) in boxes.items():
        im = next(i for i in m.images.values() if int(i.name[6:11]) == n)
        cam = m.camera(im.camera_id)
        pts = [p for p in im.points2D if p.has_point3D()]
        ori = np.array([p.xy for p in pts]) * 300 / cam.width
        u, v = 225 - ori[:, 1], ori[:, 0]
        ids.update(
            p.point3D_id
            for p, ok in zip(pts, (u > x) & (u < X) & (v > y) & (v < Y))
            if ok
        )
    xyz = np.array([m.point3D(i).xyz for i in sorted(ids)]) @ r.T * s + t
    rng = np.random.default_rng(42)
    best = 0
    for i in range(600):
        a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
        norm = np.cross(b - a, c - a)
        norm /= max(1e-10, np.linalg.norm(norm))
        if axis is not None and abs(norm @ axis) < 0.85:
            continue
        use = abs((xyz - a) @ norm) < 0.04
        if use.sum() > best:
            best = use.sum()
            which = use
    q = xyz[which]
    n = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][-1]
    return q.mean(0), n, best

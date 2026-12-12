"""Carve garden and sky from the exterior using photographed building silhouettes."""

import cv2 as cv
import numpy as np
from facade import project
from reconstruct import survey
from wall_controls import raw

OUTLINES = {
    151: [
        (0, 0),
        (479, 0),
        (479, 431),
        (414, 449),
        (414, 540),
        (284, 531),
        (116, 561),
        (0, 544),
    ],
    154: [
        (0, 0),
        (137, 0),
        (146, 96),
        (357, 122),
        (375, 418),
        (186, 514),
        (173, 562),
        (96, 564),
        (77, 639),
        (0, 639),
    ],
    157: [
        (0, 476),
        (12, 358),
        (6, 349),
        (15, 291),
        (38, 266),
        (17, 249),
        (78, 200),
        (115, 211),
        (179, 162),
        (176, 98),
        (242, 32),
        (346, 53),
        (410, 27),
        (476, 156),
        (479, 157),
        (479, 639),
        (0, 639),
    ],
    159: [
        (92, 530),
        (110, 390),
        (120, 321),
        (107, 319),
        (112, 269),
        (134, 234),
        (106, 213),
        (154, 160),
        (199, 162),
        (250, 111),
        (242, 33),
        (272, 0),
        (479, 0),
        (479, 619),
        (320, 592),
        (221, 565),
        (183, 564),
    ],
    160: [
        (219, 511),
        (226, 370),
        (227, 300),
        (211, 295),
        (210, 259),
        (228, 210),
        (199, 197),
        (241, 126),
        (280, 126),
        (334, 56),
        (335, 0),
        (479, 0),
        (479, 592),
        (357, 554),
    ],
}


def keep_house(xyz):
    inside = np.zeros(len(xyz), np.uint8)
    outside = np.zeros_like(inside)
    for n, outline in OUTLINES.items():
        mask = np.zeros((720, 960), np.uint8)
        cv.fillPoly(mask, [raw(outline, True).astype(np.int32)], 1)
        # Disregard a narrow border to tolerate uncertainty in the camera and tracing.
        wide = cv.dilate(mask, np.ones((13, 13), np.uint8))
        uv, z = project(survey.index[n], xyz)
        u, v = np.rint(np.clip(uv, -10000, 10000)).astype(int).T
        seen = (z > 0.2) & (u >= 0) & (u < 960) & (v >= 0) & (v < 720)
        u, v = u.clip(0, 959), v.clip(0, 719)
        inside += seen & (mask[v, u] > 0)
        outside += seen & (wide[v, u] == 0)
    return (inside >= 2) & (outside == 0)


def crop_mesh(parts):
    cleaned = []
    for p, c, f, n in parts:
        if not len(f):
            continue
        selected = keep_house(p)
        faces = f[selected[f].all(axis=1)]
        if len(faces):
            ids, idx = np.unique(faces, return_inverse=True)
            cleaned.append((p[ids], c[ids], idx.reshape(-1, 3), n))
    return cleaned

"""Locally planar inverse-depth interpolation with independent cross-view checks."""

import cv2 as cv
import numpy as np
from skimage.segmentation import slic
from scipy.ndimage import find_objects
from stereo import select_pairs


def fill_depths(views, maps):
    neighbors = [[] for _ in views]
    for i, j in select_pairs(views, 4):
        neighbors[i].append(j)
        neighbors[j].append(i)
    refined = []
    for i, (view, depth) in enumerate(zip(views, maps)):
        output = depth.copy()
        h, w = depth.shape
        labels = slic(
            view.image[:, :, ::-1],
            n_segments=max(100, h * w // 780),
            compactness=9,
            start_label=1,
            channel_axis=-1,
        )
        candidate = np.zeros_like(depth)
        for label, box in enumerate(find_objects(labels), 1):
            if box is None:
                continue
            zone = labels[box] == label
            z = depth[box]
            known = zone & (z > 0)
            yy, xx = np.nonzero(known)
            if (
                len(xx) < 20
                or len(xx) < zone.sum() * 0.11
                or np.std(xx) < 2
                or np.std(yy) < 2
            ):
                continue
            med = np.median(z[known])
            A = np.column_stack([xx, yy, np.ones(len(xx))])
            inv = med / z[known]
            ok = np.abs(inv - 1) < 0.25
            for _ in range(2):
                if ok.sum() < 16:
                    break
                coef = np.linalg.lstsq(A[ok], inv[ok], rcond=None)[0]
                ok = np.abs(A @ coef - inv) < 0.018
            if ok.sum() < max(16, 0.73 * len(xx)):
                continue
            distance = cv.distanceTransform((~known).astype("u1"), cv.DIST_L2, 3)
            y, x = np.nonzero(zone & (z == 0) & (distance < 24) & view.valid[box])
            if not len(x):
                continue
            estimates = coef[0] * x + coef[1] * y + coef[2]
            good = (estimates > 0.72) & (estimates < 1.38)
            candidate[box][y[good], x[good]] = med / estimates[good]
        y, x = np.nonzero(candidate)
        if len(x):
            z = candidate[y, x]
            rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(view.K).T
            xyz = (rays * z[:, None]) @ view.R + view.center
            votes = np.zeros(len(z), np.uint8)
            support = votes.copy()
            contradictions = votes.copy()
            color = view.image[y, x].astype("i2")
            for j in neighbors[i]:
                other = views[j]
                q = (xyz - other.center) @ other.R.T
                px = q @ other.K.T
                ij = np.rint(px[:, :2] / np.maximum(0.001, q[:, 2:])).astype("i4")
                u, v = ij.T
                H, W = maps[j].shape
                valid = (q[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
                u = u.clip(0, W - 1)
                v = v.clip(0, H - 1)
                valid &= other.valid[v, u]
                dz = maps[j][v, u]
                diff = (dz - q[:, 2]) / np.maximum(0.001, q[:, 2])
                photo = np.abs(other.image[v, u].astype("i2") - color).mean(axis=1) < 22
                votes += valid & photo & ((dz == 0) | (abs(diff) < 0.035))
                support += valid & photo & (dz > 0) & (abs(diff) < 0.035)
                contradictions += valid & (dz > 0) & (diff > 0.055)
            good = (votes >= 2) & (support >= 1) & (contradictions == 0)
            output[y[good], x[good]] = z[good]
        refined.append(output)
    return refined

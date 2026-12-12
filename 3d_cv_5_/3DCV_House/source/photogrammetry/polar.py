"""Log-polar stereo for cameras translating along their optical axes.

With Z parallel to the camera baseline B, the two transverse coordinates
of a scene point are identical. Its radial image slopes are rho_a=L/Z
and rho_b=L/(Z-B). On the grid u=-s*log(rho), v=s*azimuth their horizontal
disparity is s*log(Z/(Z-B)). This avoids a planar warp through the epipole.
"""
import cv2 as cv
import numpy as np


def applicable(a, b):
    v = b.center - a.center
    length = np.linalg.norm(v)
    return (
        length > 1e-8
        and min(abs(v @ a.R[2]), abs(v @ b.R[2])) > 0.71 * length
        and a.R[2] @ b.R[2] > 0.5
    )


def polar_stereo(a, b):
    axis = b.center - a.center
    length = np.linalg.norm(axis)
    axis = axis / length
    if axis @ a.R[2] < 0:
        result = polar_stereo(b, a)
        return None if result is None else result[::-1]
    vertical = np.cross(axis, a.R[0])
    vertical /= np.linalg.norm(vertical)
    basis = np.stack((np.cross(vertical, axis), vertical, axis))
    _, hits, _ = np.intersect1d(a.ids, b.ids, assume_unique=True, return_indices=True)
    cloud = (a.points[hits] - a.center) @ basis.T
    cloud = cloud[cloud[:, 2] > length * 1.1]
    if len(cloud) < 10:
        return None
    depth = cloud[:, 2]
    radial = np.linalg.norm(cloud[:, :2], axis=1)
    max_radius = np.clip(np.quantile(radial / (depth - length), 0.998) * 1.3, 1.05, 3.8)
    f = min(a.K[0, 0], b.K[0, 0])
    scale = np.clip(f * 0.34, 55, 330)
    rows = round(2 * np.pi * scale)
    scale = rows / (2 * np.pi)
    cols = int(np.ceil(scale * np.log(max_radius / 0.044)))
    min_d, max_d = np.quantile(scale * np.log(depth / (depth - length)), [0.006, 0.994])
    offset = max(0, int(0.65 * min_d) - 4)
    num = int(16 * np.ceil(np.clip(max_d * 1.22 + 5 - offset, 32, 1.12 * scale) / 16))
    if offset + num + 12 >= cols or max_d < 2:
        return None
    border = 16
    angle = (np.arange(-border, rows + border, dtype=np.float32)[:, None]) / scale
    r = float(max_radius) * np.exp(-np.arange(cols, dtype=np.float32) / scale)
    dx = np.cos(angle) * r
    dy = np.sin(angle) * r

    def warp(view):
        A = (view.K @ view.R @ basis.T).astype(np.float32)
        x, y, z = (row[0] * dx + row[1] * dy + row[2] for row in A)
        u, v = x / np.maximum(z, 0.01), y / np.maximum(z, 0.01)
        mask = cv.remap(view.valid.astype(np.uint8), u, v, cv.INTER_NEAREST)
        mask[z <= 0.08] = 0
        mask = cv.erode(mask, np.ones((7, 7), np.uint8))
        g = cv.cvtColor(view.image, cv.COLOR_BGR2GRAY)
        g = cv.remap(g, u, v, cv.INTER_LINEAR)
        return cv.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(g), mask

    left, valid_a = warp(a)
    right, valid_b = warp(b)

    def compute(im, other, start):
        matcher = cv.StereoSGBM_create(
            minDisparity=start,
            numDisparities=num,
            blockSize=5,
            P1=200,
            P2=800,
            preFilterCap=31,
            disp12MaxDiff=1,
            uniquenessRatio=8,
            speckleWindowSize=55,
            speckleRange=2,
            mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        edge = offset + num + 4
        pad = (0, 0, edge, 0) if start >= 0 else (0, 0, 0, edge)
        p, q = [cv.copyMakeBorder(t, *pad, cv.BORDER_REPLICATE) for t in (im, other)]
        return matcher.compute(p, q)[:, pad[2] : pad[2] + cols].astype(np.float32) / 16

    forward = compute(left, right, offset)
    reverse = compute(right, left, -offset - num + 1)
    yy, xx = np.indices(left.shape, dtype=np.float32)

    def convert(view, disp, other, valid, src_mask, sign):
        u = xx - disp
        back = cv.remap(other, u, yy, cv.INTER_LINEAR)
        seen = cv.remap(src_mask, u, yy, cv.INTER_NEAREST)
        D = disp * sign
        valid = (
            (valid > 0)
            & (seen > 0)
            & (D >= max(2, offset))
            & (D <= offset + num - 1)
            & (np.abs(disp + back) < 1.15)
            & (np.abs(cv.medianBlur(D, 3) - D) < 1.5)
        )
        h, w = view.valid.shape
        y, x = np.indices((h, w), dtype=np.float32)
        transform = (basis @ view.R.T @ np.linalg.inv(view.K)).astype(np.float32)
        X, Y, Z = (row[0] * x + row[1] * y + row[2] for row in transform)
        rho = cv.magnitude(X, Y) / np.maximum(0.01, Z)
        u = (scale * np.log(float(max_radius) / np.maximum(rho, 0.001))).astype(np.float32)
        v = cv.phase(X, Y) * scale + border
        D[~valid] = 0
        disparity = cv.remap(D, u, v, cv.INTER_LINEAR)
        confidence = cv.remap(valid.astype(np.float32), u, v, cv.INTER_LINEAR)
        ok = (
            (confidence > 0.995)
            & view.valid
            & (Z > 0.05)
            & (disparity > 1)
            & (rho * disparity > 1.3)
        )
        denominator = -np.expm1(-disparity / scale) if sign > 0 else np.expm1(disparity / scale)
        out = np.zeros_like(disparity)
        np.divide(length, denominator * Z, out=out, where=ok)
        return out

    return (
        convert(a, forward, reverse, valid_a, valid_b, 1),
        convert(b, reverse, forward, valid_b, valid_a, -1),
    )

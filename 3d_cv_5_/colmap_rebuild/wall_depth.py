"""Use existing photographic wall outlines and new camera/depth observations."""

import numpy as np
import cv2 as cv
from facade import WALLS
from wall_controls import PANELS, raw


def augment(views, maps, model, scale):
    result = [d.copy() for d in maps]
    index = {int(v.name[6:11]): i for i, v in enumerate(views)}
    images = {int(im.name[6:11]): im for im in model.images.values()}
    controls = list(WALLS) + [
        (n, p, outline, holes) for _, _, n, p, outline, holes in PANELS
    ]
    controls.append((154, True, [(150, 97), (348, 121), (346, 134), (150, 110)], []))
    rng = np.random.default_rng(42)
    added = 0
    for n, p, outline, holes in controls:
        if n not in index:
            continue
        i = index[n]
        v = views[i]
        cam = model.camera(images[n].camera_id)

        def poly(points):
            uv = raw(points, p) * cam.width / 960
            normalized = cam.cam_from_img(uv)
            return np.rint(normalized * np.diag(v.K)[:2] + v.K[:2, 2]).astype("int32")

        mask = np.zeros(maps[i].shape, "u1")
        cv.fillPoly(mask, [poly(outline)], 1)
        for hole in holes:
            cv.fillPoly(mask, [poly(hole)], 0)
        yy, xx = np.nonzero(mask.astype(bool) & v.valid)
        if len(yy) < 80:
            continue
        rays = np.column_stack([xx, yy, np.ones(len(xx))]) @ np.linalg.inv(v.K).T @ v.R
        depths = maps[i][yy, xx]
        k = np.flatnonzero(depths > 0)
        if len(k) < 45:
            continue
        k = rng.choice(k, min(1500, len(k)), replace=False)
        points = v.center + rays[k] * depths[k, None]
        # Independent views must later confirm each predicted plane sample.
        best = 0
        plane = None
        for _ in range(110):
            a, b, c = points[rng.choice(len(points), 3, replace=False)]
            norm = np.cross(b - a, c - a)
            norm /= max(1e-10, np.linalg.norm(norm))
            ok = np.abs((points - a) @ norm) * scale < 0.045
            if ok.sum() > best:
                best = ok.sum()
                plane = ok
        if best < max(35, 0.46 * len(points)):
            continue
        cloud = points[plane]
        center = cloud.mean(0)
        normal = np.linalg.svd(cloud - center, full_matrices=False)[2][-1]
        den = rays @ normal
        z = np.divide(
            (center - v.center) @ normal,
            den,
            out=np.zeros(len(den)),
            where=abs(den) > 1e-7,
        )
        xyz = v.center + rays * z[:, None]
        valid = (
            (z > 0)
            & (z * scale < 22)
            & ((depths == 0) | (abs(depths - z) * scale < 0.12))
        )
        rgb = v.image[yy, xx].astype("i2")
        votes = np.zeros(len(yy), "u1")
        supports = votes.copy()
        contradictions = votes.copy()
        tests = []
        for j, w in enumerate(views):
            if j == i or v.R[2] @ w.R[2] < 0.55:
                continue
            q = (xyz - w.center) @ w.R.T
            uv = (q @ w.K.T)[:, :2] / np.maximum(0.001, q[:, 2:])
            h, width = maps[j].shape
            u, b = np.rint(np.clip(uv, -1e5, 1e5)).astype(int).T
            inside = (q[:, 2] > 0) & (u >= 0) & (u < width) & (b >= 0) & (b < h)
            u = u.clip(0, width - 1)
            b = b.clip(0, h - 1)
            depth = maps[j][b, u]
            error = (depth - q[:, 2]) * scale
            consistent = abs(error) < 0.13
            similar = np.abs(w.image[b, u].astype("i2") - rgb).mean(1) < 19
            ok = inside & w.valid[b, u] & similar & ((depth == 0) | consistent)
            votes += ok
            supports += ok & (depth > 0)
            contradictions += inside & (depth > 0) & (error > 0.25)
            tests.append((j, u, b, ok, q[:, 2]))
        ok = (
            valid
            & (votes >= 2)
            & (contradictions == 0)
            & ((supports > 0) | (votes >= 3))
        )
        added += np.count_nonzero(ok & (depths == 0))
        result[i][yy[ok], xx[ok]] = z[ok]
        for j, u, b, visible, d in tests:
            use = ok & visible & (result[j][b, u] == 0)
            result[j][b[use], u[use]] = d[use]
    return result, added

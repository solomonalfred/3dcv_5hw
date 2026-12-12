"""Verify photo-triangulated surfaces in other posed cameras and keep nearby depth-consistent triangles."""

import json
import sys
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from common import DEST, trim, ROOMS, EXTERIOR
from extended_views import JOBS, CACHE, cameras, view
from sgbm_seminar import voxel_keys


def load_views(job):
    root = CACHE / job
    meta = json.loads((root / "stereo.json").read_text())
    rows = cameras(job, meta["width"])
    return [
        (
            n,
            view(n, rows[n], meta["width"]),
            np.load(root / f"depth_{i:06}.npy", mmap_mode="r"),
        )
        for i, n in enumerate(meta["frames"])
    ]


def allowed(job, v, w):
    label = JOBS[job][0]
    x, y, z = w.T
    valid = (
        np.isfinite(w).all(1)
        & (abs(x) < 15)
        & (y > -9)
        & (y < 25)
        & (z > -4)
        & (z < 11)
    )
    if job.startswith("rear"):
        # The georeferenced rear bay gives a local anchor for the rear elevation and its courtyard.
        valid &= (y > 8.6) & (y < 23) & (x > -12.5) & (x < 11)
    elif label in EXTERIOR:
        valid &= (y < 5.5) & (x > -9.4) & (x < 11) & ((y < 1.6) | (z > 3.9))
    else:
        ids = np.flatnonzero(valid)
        keep = trim(label, w, ids[:, None].repeat(3, axis=1))[:, 0]
        valid[:] = False
        valid[keep] = True
        models = json.loads((DEST / "geometry_FlexGlue.json").read_text())["mirrors"]
        if label in models:
            model = models[label]
            poly = np.asarray(model["boundary"])
            normal = np.array(model["normal"])
            rr = w - v.center
            den = rr @ normal
            t = (model["offset"] - v.center @ normal) / np.where(
                abs(den) > 1e-8, den, 1e-8
            )
            inside = (t > 0) & (t < 1.015) & valid
            ids = np.flatnonzero(inside)
            if len(ids):
                u, s, vh = np.linalg.svd(poly - poly.mean(0), full_matrices=False)
                axes = vh[:2].T
                p = (poly - poly.mean(0)) @ axes
                hit = (v.center + rr[ids] * t[ids, None] - poly.mean(0)) @ axes
                hull = cv.convexHull(p.astype("f4")).reshape(-1, 2)
                edges = np.roll(hull, -1, axis=0) - hull
                delta = hit[:, None, :] - hull[None]
                cross = (
                    edges[None, :, 0] * delta[:, :, 1]
                    - edges[None, :, 1] * delta[:, :, 0]
                )
                valid[ids[(cross >= -0.012).all(1) | (cross <= 0.012).all(1)]] = False
    return valid


def project(v, w):
    q = (w - v.center) @ v.R.T
    uv = q @ v.K.T
    uv = uv[:, :2] / np.maximum(0.05, q[:, 2:])
    return uv, q[:, 2]


def evidence(vs, i, w, col, ids, maxviews=9):
    _, v, _ = vs[i]
    h, k = v.image.shape[:2]
    choices = []
    for j, (_, o, d) in enumerate(vs):
        bd = np.linalg.norm(v.center - o.center)
        if i == j or bd < 0.11 or bd > 6.5 or v.R[2] @ o.R[2] < 0.22:
            continue
        common = np.intersect1d(v.ids, o.ids, assume_unique=True).size
        if common < 8:
            continue
        choices.append((common * np.clip(bd, 0.1, 1.3) ** 0.5, j))
    score = np.zeros(len(ids), "u1")
    strict = score.copy()
    for _, j in sorted(choices, reverse=True)[:maxviews]:
        _, o, d = vs[j]
        p, dep = project(o, w[ids])
        x, y = np.rint(p).astype("i4").T
        visible = (dep > 0.25) & (x >= 2) & (x < k - 2) & (y >= 2) & (y < h - 2)
        jj = np.flatnonzero(visible)
        xx = x[jj]
        yy = y[jj]
        err = abs(d[yy, xx] - dep[jj])
        cd = abs(o.image[yy, xx].astype("i2") - col[ids[jj]]).mean(1)
        good = (err < 0.025 + 0.015 * dep[jj]) & (cd < 32) & o.valid[yy, xx]
        score[jj] += good
        strict[jj] += good & (err < 0.017 + 0.010 * dep[jj]) & (cd < 22)
    return score, strict


def run(job):
    cv.setNumThreads(1)
    target = CACHE / job / "mesh"
    target.mkdir(exist_ok=True)
    if (target / "counts.json").is_file():
        return
    vs = load_views(job)
    seen = {"verified": np.empty(0, "i8"), "strict": np.empty(0, "i8")}
    order = sorted(
        range(len(vs)), key=lambda i: np.count_nonzero(vs[i][2][::8, ::8]), reverse=True
    )
    stats = {}
    for i in order:
        n, v, d = vs[i]
        if job == "rear_garden" and n < 133:
            continue
        if np.max(abs(v.center)) > 34:
            continue
        step = 5
        h, k = d.shape
        y, x = np.mgrid[3 : h - 3 : step, 3 : k - 3 : step]
        depth = d[y, x]
        around = np.stack([depth, d[y + 2, x], d[y - 2, x], d[y, x + 2], d[y, x - 2]])
        valid = (
            (around.min(0) > 0.2)
            & (depth < 16)
            & (np.ptp(around, axis=0) < 0.075 + 0.05 * depth)
            & v.valid[y, x]
        )
        ray = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(v.K).T
        w = (ray * depth[..., None] @ v.R + v.center).reshape(-1, 3)
        ok = valid.ravel() & allowed(job, v, w)
        col = v.image[y, x].reshape(-1, 3).astype("i2")
        ids = np.flatnonzero(ok)
        if not len(ids):
            continue
        votes, strict = evidence(vs, i, w, col, ids)
        support = np.zeros(len(w), "u1")
        support[ids] = votes
        corroborated = np.zeros(len(w), "u1")
        corroborated[ids] = strict
        nr, nc = depth.shape
        a = np.arange(nr * nc).reshape(nr, nc)[:-1, :-1].ravel()
        faces = np.vstack([np.c_[a, a + nc, a + 1], np.c_[a + 1, a + nc, a + nc + 1]])
        faces = faces[(support[faces].min(1) > 0) & (support[faces].sum(1) >= 5)]
        if not len(faces):
            continue
        tri = w[faces]
        edges = np.roll(tri, 1, axis=1) - tri
        nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        size = np.linalg.norm(nn, axis=1)
        eye = v.center - tri[:, 0]
        keep = (
            np.linalg.norm(edges, axis=2).max(1)
            < 0.035 + 0.045 * depth.ravel()[faces].mean(1)
        ) & (np.sum(nn * eye, axis=1) > 0.14 * size * np.linalg.norm(eye, axis=1))
        if JOBS[job][0] not in EXTERIOR:
            keep &= abs(nn[:, 2]) < 0.52 * size
        faces = faces[keep]
        stats[n] = {}
        if not len(faces):
            continue
        for mode, mask in [
            ("strict", corroborated[faces].min(1) >= 2),
            ("verified", np.ones(len(faces), bool)),
        ]:
            f = faces[mask]
            keys = voxel_keys(w[f].mean(1), 0.033)
            new = ~np.isin(keys, seen[mode])
            f = f[new]
            seen[mode] = np.union1d(seen[mode], keys[new])
            if len(f) < 12:
                continue
            u, inv = np.unique(f, return_inverse=True)
            uv = np.c_[x.ravel()[u] + 0.5, y.ravel()[u] + 0.5] / [k, h]
            lo = np.maximum([0, 0], np.floor(uv.min(0) * [k, h]).astype(int) - 3)
            hi = np.minimum([k, h], np.ceil(uv.max(0) * [k, h]).astype(int) + 3)
            _, tex = cv.imencode(
                ".jpg",
                v.image[lo[1] : hi[1], lo[0] : hi[0]],
                [cv.IMWRITE_JPEG_QUALITY, 94],
            )
            np.savez_compressed(
                target / f"{mode}_{n}.npz",
                w=w[u].astype("f4"),
                f=inv.reshape(-1, 3).astype("u4"),
                uv=((uv * [k, h] - lo) / (hi - lo)).astype("f4"),
                atlas=tex,
            )
            stats[n][mode] = len(f)
    (target / "counts.json").write_text(json.dumps(stats))
    print(job, {m: sum(a.get(m, 0) for a in stats.values()) for m in seen}, flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, sys.argv[1:]))

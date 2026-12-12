"""Triangulate verified depth pixels; never connect across a disparity discontinuity."""

import json
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np
from common import (
    CACHE_ROOT,
    ROOMS,
    EXTERIOR,
    calibration,
    project,
    trim,
    site_points,
    ALIGN,
)
from build import CONTROLS, site_ok
from wall_consensus import data, vector, photo
from sweep import METHODS, directory
from sgbm_seminar import voxel_keys


def image_xy(cam, w):
    uv, z = project(cam, w)
    x, y = np.rint(uv - 0.5).astype("i4").T
    return (
        x.clip(0, 959),
        y.clip(0, 719),
        (z > 0.1) & (x > 0) & (x < 959) & (y > 0) & (y < 719),
    )


def run(job):
    method, label = job
    root = CACHE_ROOT / "detail_mesh" / method / label
    root.mkdir(exist_ok=True, parents=True)
    if (root / "frames.json").exists():
        return
    cams = data(label, directory(method, label))
    survey = {r["n"]: calibration(r) for r in ROOMS[label]}
    shapes = {
        int(n): np.asarray(s, "f4")
        for n, s in CONTROLS["silhouettes"].get(label, {}).items()
    }
    seen = np.empty(0, "i8")
    results = []
    order = sorted(
        range(len(cams)),
        key=lambda i: np.count_nonzero(cams[i]["d"][::8, ::8]),
        reverse=True,
    )
    for i in order:
        c = cams[i]
        d = c["d"]
        step = 6
        y, x = np.mgrid[3:718:step, 3:958:step]
        z = d[y, x] * c["scale"]
        w = vector(c, x, y) * z[..., None] @ c["B"].T + c["C"]
        h, k = z.shape
        w = w.reshape(-1, 3)
        ok = (
            (z > 0.2)
            & (z < 15)
            & (d[y - 2, x] > 0)
            & (d[y + 2, x] > 0)
            & (d[y, x - 2] > 0)
            & (d[y, x + 2] > 0)
        )
        if label in EXTERIOR:
            X, Y, Z = w.T
            ok &= (
                (X > -13) & (X < 13) & (Y > -3) & (Y < 24) & (Z > -0.45) & (Z < 9.5)
            ).reshape(ok.shape)
        ids = np.flatnonzero(ok.ravel())
        faces = trim(label, w, ids[:, None].repeat(3, 1))
        ids = faces[:, 0]
        if shapes:
            pre = w[ids]
            if label in ALIGN["registration"]:
                reg = ALIGN["registration"][label]
                pre = (
                    (pre - np.asarray(reg["translation"]))
                    @ np.asarray(reg["rotation"])
                    / reg["scale"]
                )
            ids = ids[site_ok(label, pre, survey, shapes)]
        xx, yy, valid = image_xy(c, w[ids])
        ids = ids[valid]
        xx = xx[valid]
        yy = yy[valid]
        pix = photo(c["n"])[yy, xx]
        votes = np.zeros(len(ids), "u1")
        ws = w[ids]
        neighbours = sorted(
            (o for o in cams if np.linalg.norm(o["C"] - c["C"]) > 0.10),
            key=lambda o: abs(c["n"] - o["n"]),
        )[:7]
        for o in neighbours:
            q = (ws - o["C"]) @ o["B"]
            dep = q[:, 2]
            k0 = o["K"]
            uv = q[:, :2] / np.maximum(0.05, dep[:, None]) * k0[0, 0] + k0[:2, 2] - 0.5
            px, py = np.rint(uv).astype("i4").T
            valid = (dep > 0.1) & (px > 0) & (py > 0) & (px < 959) & (py < 719)
            obs = o["d"][py.clip(0, 719), px.clip(0, 959)] * o["scale"]
            valid &= abs(obs - dep) < (0.016 + 0.012 * dep)
            jj = np.flatnonzero(valid)
            ux, uy, front = image_xy(o, ws[jj])
            other = photo(o["n"])[uy, ux]
            diff = abs(other.astype("i2") - pix[jj]).mean(1)
            votes[jj] += front & (diff < 23)
        ok[:] = False
        ok.ravel()[ids[votes >= 2]] = True
        a = np.arange(h * k).reshape(h, k)[:-1, :-1]
        f = np.vstack(
            [
                np.c_[a.ravel(), (a + k).ravel(), (a + 1).ravel()],
                np.c_[(a + 1).ravel(), (a + k).ravel(), (a + k + 1).ravel()],
            ]
        )
        f = f[ok.ravel()[f].all(1)]
        if not len(f):
            continue
        side = np.roll(w[f], 1, axis=1) - w[f]
        length = np.linalg.norm(side, axis=2).max(1)
        f = f[length < 0.028 + 0.045 * z.ravel()[f].mean(1)]
        if not len(f):
            continue
        # Reject folds with a normal almost tangent to the viewing ray.
        v = w[f]
        nn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        eye = c["C"] - v[:, 0]
        f = f[
            np.einsum("ij,ij->i", nn, eye)
            > 0.15 * np.linalg.norm(nn, axis=1) * np.linalg.norm(eye, axis=1)
        ]
        if not len(f):
            continue
        key = voxel_keys(w[f].mean(1), 0.027)
        novel = ~np.isin(key, seen)
        f = f[novel]
        seen = np.union1d(seen, key[novel])
        if len(f) < 25:
            continue
        used, inv = np.unique(f, return_inverse=True)
        uv, _ = project(c, w[used])
        np.savez_compressed(
            root / f"{c['n']}.npz",
            w=w[used].astype("f4"),
            faces=inv.reshape(-1, 3).astype("u4"),
            uv=(uv / [960, 720]).astype("f4"),
        )
        results.append(c["n"])
    (root / "frames.json").write_text(json.dumps(results))
    print("depth mesh", method, label, len(results), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, [(m, l) for m in METHODS for l in ROOMS], chunksize=1))

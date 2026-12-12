"""Fit supported vertical surfaces, then test each texel against separate depth maps."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2 as cv
import numpy as np

from common import (
    ALIGN,
    CACHE_ROOT,
    DEST,
    RECIPE,
    ROOMS,
    WALLS,
    calibration,
    corrected_row,
    image,
    trim,
    EXTERIOR,
)
from sweep import METHODS, directory

PITCH = 0.014


def data(label, folder):
    meta = json.loads((folder / "native.json").read_text())
    rows = {r["n"]: r for r in ROOMS[label]}
    output = []
    for i, record in enumerate(meta["per_view"]):
        if record["valid_fraction"] <= 0:
            continue
        n = int(record["name"][6:11])
        c = calibration(corrected_row(label, rows[n]))
        c["d"] = np.load(folder / f"depth_{i:06}.npy", mmap_mode="r")
        c["scale"] = ALIGN["registration"].get(label, {}).get("scale", 1.0)
        output.append(c)
    return output


def vector(cam, x, y):
    k = cam["K"]
    return np.stack(
        [(x + 0.5 - k[0, 2]) / k[0, 0], (y + 0.5 - k[1, 2]) / k[1, 1], np.ones_like(x)],
        axis=-1,
    )


def sampled(c):
    d = c["d"]
    y, x = np.mgrid[4 : d.shape[0] - 4 : 10, 4 : d.shape[1] - 4 : 10]
    z = d[y, x]

    def lift(x, y):
        return vector(c, x, y) * (d[y, x] * c["scale"])[..., None] @ c["B"].T

    dx = lift(x + 3, y) - lift(x - 3, y)
    dy = lift(x, y + 3) - lift(x, y - 3)
    norm = np.cross(dx, dy)
    length = np.linalg.norm(norm, axis=2)
    limits = np.stack([d[y, x + 3], d[y, x - 3], d[y + 3, x], d[y - 3, x], z])
    good = (
        (limits.min(0) > 0.12)
        & (z < 16)
        & (np.ptp(limits, axis=0) < 0.025 * z + 0.025)
        & (length > 1e-8)
        & (abs(norm[:, :, 2]) < 0.40 * length)
    )
    return (lift(x, y) + c["C"])[good], (norm[good] / length[good, None])[:, :2]


def fixed(name, labels, u, z):
    p = WALLS[name]
    return dict(
        name=name,
        labels=labels,
        normal=p["normal"],
        offset=p["offset"],
        u=u,
        z=z,
        source="survey",
    )


def surfaces():
    left, right = [WALLS["porch_" + e]["xy"][0] for e in ("left", "right")]
    specs = [
        fixed("west_front", ["Side wall"], [-8.12, left + 0.04], [-0.1, 7.3]),
        fixed(
            "porch",
            ["Entrance", "Front return"],
            [left - 0.04, right + 0.04],
            [-0.1, 4.58],
        ),
        fixed("east_front", ["Front return"], [right - 0.43, 9.1], [-0.1, 7.25]),
        fixed("west_side", ["Side wall"], [-14.5, -1.55], [-0.15, 7.35]),
    ]
    rng = np.random.default_rng(42)
    for label in ROOMS:
        if label in EXTERIOR and label != "Bay windows":
            continue
        views = data(label, CACHE_ROOT / label)
        samples = [sampled(c) for c in views]
        w = np.vstack([s[0] for s in samples])
        normals = np.vstack([s[1] for s in samples])
        camids = np.concatenate([np.full(len(s[0]), i) for i, s in enumerate(samples)])
        if len(w) > 35000:
            ids = rng.choice(len(w), 35000, replace=False)
            w, normals, camids = w[ids], normals[ids], camids[ids]
        ids = trim(label, w, np.arange(len(w))[:, None].repeat(3, axis=1))[:, 0]
        w, normals, camids = w[ids], normals[ids], camids[ids]
        for j in range(5):
            if len(w) < 250:
                break
            best = 0
            for _ in range(280):
                a, b = rng.choice(len(w), 2, replace=False)
                delta = w[b, :2] - w[a, :2]
                if np.linalg.norm(delta) < 0.6:
                    continue
                n = delta[::-1] * [1, -1] / np.linalg.norm(delta)
                ok = (abs((w[:, :2] - w[a, :2]) @ n) < 0.055) & (
                    abs(normals @ n) > 0.83
                )
                count = ok.sum()
                if count > best:
                    best = count
                    keep = ok
            if best < 140:
                break
            q = w[keep, :2]
            n = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][-1]
            off = float(np.median(q @ n))
            keep = (abs(w[:, :2] @ n - off) < 0.055) & (abs(normals @ n) > 0.83)
            t = n[::-1] * [1, -1]
            u = np.percentile(w[keep, :2] @ t, [1, 99])
            z = np.percentile(w[keep, 2], [1, 99])
            if (
                np.ptp(u) > 0.65
                and np.ptp(z) > 0.75
                and np.ptp(u) * np.ptp(z) > 1.4
                and np.unique(camids[keep]).size >= 3
            ):
                specs.append(
                    dict(
                        name=f"{label}_{j + 1}",
                        labels=[label],
                        normal=n.tolist(),
                        offset=off,
                        u=u.tolist(),
                        z=z.tolist(),
                        source="vertical RANSAC",
                        inliers=int(keep.sum()),
                    )
                )
            w, normals, camids = w[~keep], normals[~keep], camids[~keep]
    (DEST / "planes.json").write_text(json.dumps(specs, indent=2))
    return specs


@lru_cache(40)
def photo(n):
    return image(n)


def grid(s, pitch=PITCH):
    u = np.arange(s["u"][0], s["u"][1] + pitch / 2, pitch)
    z = np.arange(s["z"][1], s["z"][0] - pitch / 2, -pitch)
    uu, zz = np.meshgrid(u, z)
    n = np.asarray(s["normal"])
    w = np.dstack([uu[..., None] * (n[::-1] * [1, -1]) + s["offset"] * n, zz])
    return w


def candidates(s, w, views):
    # A source contributes only where its independently estimated depth reaches this plane.
    h, k = w.shape[:2]
    points = w.reshape(-1, 3)
    colors = []
    weights = []
    centers = []
    for c in views:
        q = (points - c["C"]) @ c["B"]
        depth = q[:, 2]
        cos = np.abs((points[:, :2] - c["C"][:2]) @ s["normal"]) / np.maximum(
            np.linalg.norm(q, axis=1), 0.0001
        )
        p = q[:, :2] / np.maximum(0.1, depth[:, None])
        intr = c["K"]
        uv = np.rint(p * intr[0, 0] + intr[:2, 2] - 0.5).astype("i4")
        x, y = uv.T
        valid = (
            (depth > 0.18)
            & (depth < 19)
            & (x > 1)
            & (y > 1)
            & (x < 958)
            & (y < 718)
            & (cos > 0.22)
        )
        ii = np.flatnonzero(valid)
        if len(ii) < 16:
            continue
        x, y = x[ii], y[ii]
        d = c["d"][y, x] * c["scale"]
        tol = 0.023 + 0.012 * depth[ii]
        err = abs(d - depth[ii])
        ii, err, tol = ii[err < tol], err[err < tol], tol[err < tol]
        if len(ii) < 16:
            continue
        raw = (
            p[ii]
            * (1 + c["D"][0] * np.square(p[ii]).sum(1, keepdims=True))
            * intr[0, 0]
            + intr[:2, 2]
            - 0.5
        )
        raw = np.rint(raw).astype("i4")
        x, y = raw.T
        valid = (x >= 0) & (x < 960) & (y >= 0) & (y < 720)
        if len(c["mirror"]):
            mask = np.ones((720, 960), "u1")
            cv.fillConvexPoly(mask, np.rint(c["mirror"]).astype("i4"), 0)
            mask = cv.erode(mask, np.ones((9, 9), "u1"))
            valid &= mask[y.clip(0, 719), x.clip(0, 959)] > 0
        ii = ii[valid]
        pix = photo(c["n"])[y[valid], x[valid]]
        weight = (1 - 0.5 * err[valid] / tol[valid]) * cos[ii] / np.sqrt(depth[ii])
        color = np.zeros((len(points), 3), "u1")
        score = np.zeros(len(points), "f4")
        color[ii] = pix
        score[ii] = weight
        colors.append(color)
        weights.append(score)
        centers.append(c["C"])
    return colors, weights, centers


def fuse(s, views):
    w = grid(s)
    h, k = w.shape[:2]
    colors, ws, cs = candidates(s, w, views)
    # Use the sharpest/frontmost observed color with geometrically independent support.
    best = np.zeros(h * k, "f4")
    tex = np.zeros((h * k, 3), "u1")
    for i, (rgb, weight) in enumerate(zip(colors, ws)):
        ids = np.flatnonzero(weight > 0)
        votes = np.zeros(len(ids), "u1")
        for j, other in enumerate(colors):
            if i == j or np.linalg.norm(cs[i] - cs[j]) < 0.10:
                continue
            yes = ws[j][ids] > 0
            sub = np.flatnonzero(yes)
            diff = abs(rgb[ids[sub]].astype("i2") - other[ids[sub]]).sum(1)
            votes[sub] += diff < 64
        score = weight[ids] * (1 + 0.15 * votes)
        use = (votes >= 1) & (score > best[ids])
        ids = ids[use]
        best[ids] = score[use]
        tex[ids] = rgb[ids]
    valid = (best > 0).reshape(h, k)
    if s["name"] in ("west_front", "porch", "east_front", "west_side"):
        b, g, r = tex.astype("i2").T
        valid &= ((r > b + 21) & (g > b + 9) & (r > g - 7)).reshape(h, k)
    if s["labels"][0] not in EXTERIOR:
        ids = np.flatnonzero(valid.ravel())
        faces = trim(s["labels"][0], w.reshape(-1, 3), ids[:, None].repeat(3, 1))
        valid[:] = False
        valid.ravel()[faces[:, 0]] = True
    # Remove tiny isolated islands; avoid connecting across unobserved holes.
    count, labels, stats, _ = cv.connectedComponentsWithStats(
        valid.astype("u1"), connectivity=8
    )
    sizes = stats[:, cv.CC_STAT_AREA]
    sizes[0] = 0
    valid = sizes[labels] >= 16
    return valid, tex.reshape(h, k, 3)


def run(job):
    method, label = job
    specs = json.loads((DEST / "planes.json").read_text())
    relevant = [s for s in specs if s["labels"][0] == label]
    root = CACHE_ROOT / "panels" / method
    root.mkdir(exist_ok=True, parents=True)
    views = {}
    for s in relevant:
        output = root / (s["name"] + ".npz")
        if output.is_file():
            continue
        for group in s["labels"]:
            if group not in views:
                views[group] = data(group, directory(method, group))
        good, texture = fuse(s, [c for group in s["labels"] for c in views[group]])
        np.savez_compressed(output, valid=good, texture=texture)
    print("Fused", method, label, len(relevant), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    surfaces()
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, [(m, l) for m in METHODS for l in ROOMS], chunksize=1))

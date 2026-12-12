"""Fit photographed surfaces with calibrated tracks and local five-view patch agreement."""

import json
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from common import EXTERIOR
from extended_mesh import allowed, load_views, project
from extended_views import CACHE, JOBS
from pack_house import grid_mesh

# Polygons on upright, undistorted 320px source photos. Window and mirror apertures are masked.
PANELS = {
    "rear_wall": (
        "rear_bay",
        153,
        "wall",
        [(58, 59), (159, 70), (171, 210), (144, 223), (126, 239), (74, 265), (53, 266)],
        [
            [(72, 75), (104, 77), (105, 111), (71, 108)],
            [(70, 138), (109, 139), (109, 182), (69, 181)],
            [(68, 222), (107, 221), (109, 249), (67, 248)],
        ],
    ),
    "rear_return": (
        "rear_bay",
        151,
        "wall",
        [(72, 0), (131, 0), (142, 151), (141, 231), (75, 235)],
        [
            [(80, 15), (117, 19), (118, 112), (81, 113)],
            [(82, 158), (125, 157), (124, 235), (82, 235)],
        ],
    ),
    "bay_upper": (
        "rear_bay",
        158,
        "wall",
        [(129, 22), (168, 29), (183, 214), (120, 211)],
        [
            [(137, 39), (160, 43), (162, 81), (137, 79)],
            [(136, 115), (168, 118), (172, 191), (135, 189)],
        ],
    ),
    "rear_paving": (
        "rear_bay",
        150,
        "floor",
        [(1, 245), (28, 245), (77, 253), (96, 279), (160, 311), (177, 318), (1, 318)],
        [],
    ),
    "garden_paving": (
        "rear_garden",
        174,
        "floor",
        [
            (89, 166),
            (120, 161),
            (120, 202),
            (138, 204),
            (139, 164),
            (237, 158),
            (237, 317),
            (59, 318),
            (69, 251),
        ],
        [],
    ),
    "garden_canopy": (
        "rear_garden",
        174,
        "free",
        [
            (1, 32),
            (142, 4),
            (148, 3),
            (148, 88),
            (132, 97),
            (133, 34),
            (124, 34),
            (123, 97),
            (63, 100),
            (2, 91),
        ],
        [],
    ),
    "front_gable": (
        "front_roof",
        3,
        "wall",
        [(96, 26), (145, 11), (188, 43), (185, 64), (182, 90), (143, 97), (95, 75)],
        [
            [(139, 19), (149, 20), (148, 40), (139, 38)],
            [(122, 52), (134, 48), (148, 51), (157, 62), (157, 91), (121, 90)],
        ],
    ),
    "front_upper": (
        "front_return",
        271,
        "wall",
        [
            (131, 27),
            (208, 37),
            (234, 43),
            (236, 103),
            (214, 117),
            (186, 137),
            (159, 157),
            (130, 145),
        ],
        [
            [(173, 48), (188, 43), (207, 45), (228, 59), (232, 98), (180, 103)],
            [(128, 55), (145, 54), (127, 99)],
        ],
    ),
    "green_door_wall": (
        "green",
        837,
        "wall",
        [(13, 13), (130, 31), (131, 222), (104, 210), (84, 197), (60, 179), (21, 197)],
        [
            [(82, 68), (131, 66), (130, 196), (81, 195)],
            [(34, 132), (60, 126), (76, 137), (83, 174), (74, 201), (37, 202)],
        ],
    ),
    "green_mirror_wall": (
        "green",
        837,
        "wall",
        [
            (136, 31),
            (203, 1),
            (235, 1),
            (236, 135),
            (217, 136),
            (187, 135),
            (152, 140),
            (138, 174),
        ],
        [[(176, 61), (231, 53), (232, 136), (175, 139)]],
    ),
    "peach_bed_wall": (
        "peach",
        874,
        "wall",
        [
            (2, 11),
            (229, 65),
            (238, 68),
            (238, 177),
            (200, 187),
            (200, 132),
            (120, 129),
            (120, 212),
            (97, 216),
            (47, 196),
            (1, 195),
        ],
        [
            [(77, 116), (103, 117), (105, 156), (78, 157)],
            [(119, 116), (199, 116), (201, 214), (117, 216)],
        ],
    ),
    "peach_upper": (
        "peach",
        870,
        "wall",
        [(48, 56), (231, 5), (237, 5), (237, 187), (129, 184), (89, 178), (48, 180)],
        [],
    ),
}


def raster(poly, holes, n, w, h):
    portrait = n not in (3, 4)
    shape = (w, h) if portrait else (h, w)
    a = np.zeros(shape, "u1")
    for p, val in [(poly, 1)] + [(s, 0) for s in holes]:
        cv.fillPoly(a, [np.rint(np.asarray(p) * w / 320).astype("i4")], val)
    return cv.rotate(a, cv.ROTATE_90_COUNTERCLOCKWISE) if portrait else a


def fit(w, ids, kind):
    if len(w) < 30:
        return
    rng = np.random.default_rng(42)
    if len(w) > 12000:
        sel = rng.choice(len(w), 12000, replace=False)
        w = w[sel]
        ids = ids[sel]
    test = np.arange(len(w)) % 5 == 1
    best = 0
    for _ in range(650):
        ss = w[rng.choice(np.flatnonzero(~test), 3, replace=False)]
        normal = (
            np.r_[np.diff(ss[:2, :2], axis=0)[0][::-1] * [1, -1], 0.0]
            if kind == "wall"
            else np.cross(ss[1] - ss[0], ss[2] - ss[0])
        )
        if np.linalg.norm(normal) < 1e-4:
            continue
        normal /= np.linalg.norm(normal)
        if kind == "floor" and abs(normal[2]) < 0.84:
            continue
        if kind == "free" and abs(normal[2]) < 0.28:
            continue
        off = normal @ ss[0]
        err = abs(w @ normal - off)
        num = np.minimum(1, np.maximum(0, (0.085 - err) / 0.06))[~test].sum()
        if num > best:
            best = num
            good = err < 0.06
    if best < 20:
        return
    dims = 2 if kind == "wall" else 3
    for _ in range(3):
        q = w[good & ~test]
        norm = np.linalg.svd(q[:, :dims] - q[:, :dims].mean(0), full_matrices=False)[2][
            -1
        ]
        norm = np.r_[norm, 0.0] if kind == "wall" else norm
        off = float(np.median(q @ norm))
        dist = abs(w @ norm - off)
        good = dist < 0.055
    if (good & test).sum() < 8 or good.mean() < 0.12:
        return
    return (
        norm,
        off,
        w[good],
        dict(
            seeds=len(w),
            inliers=int(good.sum()),
            test_inliers=int((good & test).sum()),
            median_error_m=float(np.median(dist[good & test])),
            sources=int(np.unique(ids[good]).size),
        ),
    )


def visible(v, p, mask=None):
    pix, z = project(v, p)
    x, y = np.rint(pix).astype("i4").T
    h, k = v.valid.shape
    ok = (z > 0.2) & (z < 24) & (x > 1) & (y > 1) & (x < k - 2) & (y < h - 2)
    x = x.clip(0, k - 1)
    y = y.clip(0, h - 1)
    ok &= v.valid[y, x]
    if mask is not None:
        ok &= mask[y, x] > 0
    return x, y, z, ok


def run(key):
    job, n, kind, poly, holes = PANELS[key]
    vs = load_views(job)
    lookup = {t[0]: t for t in vs}
    # Some globally subsampled sequences leave the annotated source between training views.
    if n not in lookup:
        from extended_views import cameras, view, HELD

        if n in HELD:
            raise ValueError("Held-out photo cannot texture a patch")
        cs = cameras(job, 768)
        anchor = view(n, cs[n], 768)
        depth = None
    else:
        _, anchor, depth = lookup[n]
    h, k = anchor.valid.shape
    mask = raster(poly, holes, n, k, h)
    ws = []
    groups = []
    for m, cam, d in vs:
        if (
            np.linalg.norm(cam.center - anchor.center) > 5
            or cam.R[2] @ anchor.R[2] < 0.3
        ):
            continue
        y, x = np.mgrid[4 : h - 4 : 8, 4 : k - 4 : 8]
        z = d[y, x]
        rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(cam.K).T
        w = (rays * z[..., None] @ cam.R + cam.center)[z > 0.15]
        px, py, dp, ok = visible(anchor, w, mask)
        if depth is not None:
            buffered = depth[py, px]
            ok &= (buffered == 0) | (abs(buffered - dp) < 0.11 + 0.018 * dp)
        col = anchor.image[py, px]
        q = vcol = cam.image[y[z > 0.15], x[z > 0.15]]
        ok &= abs(col.astype("i2") - q).mean(1) < 28
        ws.append(w[ok])
        groups.append(np.full(ok.sum(), m))
    sparse = anchor.points
    px, py, dp, ok = visible(anchor, sparse, mask)
    ws.append(sparse[ok])
    groups.append(np.full(ok.sum(), n))
    if not ws:
        return
    model = fit(np.vstack(ws), np.concatenate(groups), kind)
    if model is None:
        return
    normal, off, inliers, info = model
    step = 3
    yy, xx = np.mgrid[1 : h - 1 : step, 1 : k - 1 : step]
    shp = xx.shape
    uv = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    ray = uv @ np.linalg.inv(anchor.K).T @ anchor.R
    den = ray @ normal
    t = (off - anchor.center @ normal) / np.where(abs(den) > 0.02, den, np.inf)
    world = (anchor.center + ray * t[..., None]).reshape(-1, 3)
    valid = (mask[yy, xx] > 0) & (t > 0.2) & (t < 21) & (abs(den) > 0.16)
    ids = np.flatnonzero(valid.ravel() & allowed(job, anchor, world))
    dest = world[ids]
    a = anchor.image[yy, xx].reshape(-1, 3)[ids]
    dist = cKDTree(inliers).query(dest)[0]
    votes = np.zeros(len(ids), "i2")
    geometric = votes.copy()
    nearest = []
    used = []
    for m, cam, d in vs:
        bd = np.linalg.norm(cam.center - anchor.center)
        if m == n or bd < 0.14 or bd > 6.5 or cam.R[2] @ anchor.R[2] < 0.25:
            continue
        x, y, z, ok = visible(cam, dest)
        rgb = cam.image[y, x]
        err = abs(rgb.astype("i2") - a).mean(1)
        close = abs(d[y, x] - z) < 0.05 + 0.015 * z
        ok &= (err < 22) & (close | (d[y, x] == 0))
        votes += ok
        geometric += ok & close
        if ok.sum() > 12:
            used.append(m)
    valid[:] = False
    take = (votes >= 2) & ((geometric > 0) | (dist < 0.65) & (votes >= 3))
    valid.ravel()[ids[take]] = True
    count, labels, st, _ = cv.connectedComponentsWithStats(valid.astype("u1"))
    area = st[:, cv.CC_STAT_AREA]
    area[0] = 0
    valid = area[labels] >= 15
    if valid.sum() < 35:
        return
    col = anchor.image[yy, xx].copy()
    root = CACHE / "measured"
    root.mkdir(exist_ok=True)
    np.savez_compressed(
        root / (key + ".npz"),
        w=world.reshape(*shp, 3).astype("f4"),
        ok=valid,
        tex=col,
        eye=anchor.center,
    )
    info.update(
        job=job,
        anchor=n,
        plane=normal.tolist(),
        offset=off,
        cells=int(valid.sum()),
        verified_by=used,
    )
    print(key, info["inliers"], info["test_inliers"], int(valid.sum()), flush=True)
    return info


def add(scene):
    root = CACHE / "measured"
    results = json.loads((root / "index.json").read_text())
    count = 0
    for key in results:
        with np.load(root / (key + ".npz")) as p:
            count += grid_mesh(
                scene, "Measured / " + key, p["w"], p["ok"], p["tex"], p["eye"]
            )
    return count


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    (CACHE / "measured").mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        result = {k: r for k, r in zip(PANELS, pool.map(run, PANELS)) if r}
    (CACHE / "measured/index.json").write_text(json.dumps(result, indent=2))

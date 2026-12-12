"""Use five co-visible cameras, refine learned matches to subpixels, and refit planar observations."""

import json
from functools import lru_cache
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from common import EXTERIOR
from extended_mesh import allowed, project
from extended_views import CACHE, JOBS, HELD, cameras, view
from extended_survey import PANELS, fit, visible, raster
from guided_walkway import network
from pack_house import grid_mesh

ROOT = CACHE / "five_views"
ROOT.mkdir(exist_ok=True)


@lru_cache(4)
def camera_rows(job):
    return cameras(job, 640)


@lru_cache(24)
def get_view(job, n):
    return view(n, camera_rows(job)[n], 640)


def pair(job, a, b):
    file = ROOT / f"{job}_{a}_{b}.npz"
    if not file.exists():
        import torch

        A, B = [get_view(job, n) for n in (a, b)]
        grays = [cv.cvtColor(v.image, cv.COLOR_BGR2GRAY) for v in (A, B)]
        with torch.inference_mode():
            result = network()(
                {
                    f"image{i}": torch.from_numpy(g)[None, None].float() / 255
                    for i, g in enumerate(grays)
                }
            )
        p = result["keypoints0"].numpy()
        q = result["keypoints1"].numpy()
        conf = result["confidence"].numpy()
        usable = conf > 0.48
        p = p[usable]
        q = q[usable]
        if len(p):
            kw = dict(
                winSize=(11, 11),
                maxLevel=1,
                flags=cv.OPTFLOW_USE_INITIAL_FLOW,
                criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 20, 0.02),
            )
            orig = q.copy()
            q, st, _ = cv.calcOpticalFlowPyrLK(
                *grays, p[:, None], q[:, None].copy(), **kw
            )
            back, rt, _ = cv.calcOpticalFlowPyrLK(
                *grays[::-1], q, p[:, None].copy(), **kw
            )
            q = q[:, 0]
            ok = (
                st.ravel().astype(bool)
                & rt.ravel().astype(bool)
                & (np.linalg.norm(back[:, 0] - p, axis=1) < 0.85)
                & (np.linalg.norm(q - orig, axis=1) < 4)
            )
            p, q = p[ok], q[ok]
        if len(p):

            def P(v):
                return v.K @ np.column_stack([v.R, -v.R @ v.center])

            h = cv.triangulatePoints(P(A), P(B), p.astype("f8").T, q.astype("f8").T).T
            safe = abs(h[:, 3]) > 1e-8
            h = h[safe]
            p = p[safe]
            q = q[safe]
            w = h[:, :3] / h[:, 3:]
            ap, az = project(A, w)
            bp, bz = project(B, w)
            ca = w - A.center
            cb = w - B.center
            co = np.sum(ca * cb, axis=1) / np.maximum(
                1e-9, np.linalg.norm(ca, axis=1) * np.linalg.norm(cb, axis=1)
            )
            ok = (
                (az > 0.25)
                & (bz > 0.25)
                & (az < 22)
                & (bz < 22)
                & (co < np.cos(np.deg2rad(1.15)))
                & (np.linalg.norm(ap - p, axis=1) < 1.8)
                & (np.linalg.norm(bp - q, axis=1) < 1.8)
            )
            w, p = w[ok], p[ok]
        else:
            w = np.empty((0, 3))
        np.savez_compressed(file, w=w, p=p)
    with np.load(file) as s:
        return s["w"], s["p"]


def neighbours(job, n, mask):
    anchor = get_view(job, n)
    rows = camera_rows(job)
    w = anchor.points
    _, _, _, good = visible(anchor, w, cv.dilate(mask, np.ones((25, 25), "u1")))
    ids = anchor.ids[good]
    rank = []
    for b, row in rows.items():
        if b in HELD or b == n:
            continue
        bd = np.linalg.norm(anchor.center - row[4])
        cos = anchor.R[2] @ row[3][2]
        if not 0.11 < bd < 4.2 or cos < 0.3:
            continue
        count = np.intersect1d(ids, row[5], assume_unique=True).size
        rank.append(((count + 2) * np.sqrt(min(1.3, bd)) * cos, b))
    return [b for _, b in sorted(rank, reverse=True)[:5]]


def measure(key):
    job, n, kind, poly, holes = PANELS[key]
    anchor = get_view(job, n)
    h, k = anchor.valid.shape
    mask = raster(poly, holes, n, k, h)
    wide = cv.dilate(mask, np.ones((19, 19), "u1"))
    nb = neighbours(job, n, mask)
    obs = []
    groups = []
    for m in nb:
        w, p = pair(job, n, m)
        x, y = np.rint(p).astype("i4").T
        ok = wide[y.clip(0, h - 1), x.clip(0, k - 1)] > 0
        # Balance each measured five-pixel image cell independently of matcher salience.
        ix = np.flatnonzero(ok)
        if len(ix):
            _, j = np.unique(
                (np.floor(p[ix] / 5)).astype(int), axis=0, return_index=True
            )
            ix = ix[j]
        obs.append(w[ix])
        groups.append(np.full(len(ix), m))
    if not obs or sum(map(len, obs)) < 30:
        return
    points = np.vstack(obs)
    ids = np.concatenate(groups)
    model = fit(points, ids, kind)
    if not model:
        return
    norm, off, inliers, info = model
    if info["sources"] < 2:
        return
    # Hold a whole view pair out during the secondary normal/offset check.
    counts = sorted(((int((ids == m).sum()), m) for m in nb), reverse=True)
    split = ids == counts[1][1]
    other = (
        fit(points[~split], ids[~split], kind)
        if len(np.unique(ids[~split])) >= 2
        else None
    )
    if not other:
        return
    gap = abs(abs(norm @ other[0]) - 1)
    testerr = abs(points[split] @ other[0] - other[1])
    supported = testerr < 0.085
    if gap > 0.025 or supported.sum() < 8:
        return
    y, x = np.mgrid[1 : h - 1 : 2, 1 : k - 1 : 2]
    uv = np.stack((x, y, np.ones_like(x)), axis=-1)
    ray = uv @ np.linalg.inv(anchor.K).T @ anchor.R
    den = ray @ norm
    t = (off - anchor.center @ norm) / np.where(abs(den) > 0.02, den, np.inf)
    world = (anchor.center + ray * t[..., None]).reshape(-1, 3)
    good = (t > 0.2) & (t < 20) & (abs(den) > 0.13) & (mask[y, x] > 0)
    ix = np.flatnonzero(good.ravel() & allowed(job, anchor, world))
    dest = world[ix]
    near = cKDTree(inliers).query(dest)[0]
    col = anchor.image[y, x]
    src = col.reshape(-1, 3)[ix].astype("i2")
    votes = np.zeros(len(ix), "u1")
    for m in nb:
        cam = get_view(job, m)
        xx, yy, z, ok = visible(cam, dest)
        score = abs(cam.image[yy, xx].astype("i2") - src).mean(1)
        votes += ok & (score < 24)
    good[:] = False
    good.ravel()[ix[(votes >= 2) & (near < 1.0) & ((near < 0.4) | (votes >= 3))]] = True
    _, labs, boxes, _ = cv.connectedComponentsWithStats(good.astype("u1"))
    area = boxes[:, cv.CC_STAT_AREA]
    area[0] = 0
    good = area[labs] >= 20
    if good.sum() < 45:
        return
    np.savez_compressed(
        ROOT / (key + ".npz"),
        w=world.reshape(*x.shape, 3).astype("f4"),
        ok=good,
        tex=col,
        eye=anchor.center,
    )
    info.update(
        job=job,
        anchor=n,
        neighbours=nb,
        cells=int(good.sum()),
        holdout_pair=int(counts[1][1]),
        holdout_matches=int(supported.sum()),
        holdout_median_m=float(np.median(testerr[supported])),
    )
    print(key, info["inliers"], info["cells"], info["holdout_matches"], flush=True)
    return info


def add(scene):
    results = json.loads((ROOT / "index.json").read_text())
    count = 0
    for key in results:
        with np.load(ROOT / (key + ".npz")) as d:
            count += grid_mesh(
                scene, "Five views / " + key, d["w"], d["ok"], d["tex"], d["eye"]
            )
    return count


if __name__ == "__main__":
    cv.setNumThreads(1)
    keys = [
        "peach_bed_wall",
        "green_door_wall",
        "front_upper",
        "rear_wall",
        "front_gable",
        "garden_canopy",
        "green_mirror_wall",
        "peach_upper",
        "bay_upper",
    ]
    results = {}
    for key in keys:
        v = measure(key)
        if v:
            results[key] = v
        print("checked", key, bool(v), flush=True)
    (ROOT / "index.json").write_text(json.dumps(results, indent=2))

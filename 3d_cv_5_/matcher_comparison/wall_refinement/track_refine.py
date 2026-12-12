"""Refine subpixel track observations in five nearby views and audit every camera on disjoint tracks."""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from west_survey import AREA, TEST, Survey
from common import DEST, image, project, calibration

NEW = AREA / "track_refine"
NEW.mkdir(exist_ok=True)


@lru_cache(40)
def grey(n):
    return cv.cvtColor(image(n), cv.COLOR_BGR2GRAY)


def refine(s, n, visible, cameras):
    cam = cameras[n]
    ids, w, uv = visible[n]
    # The metric site frame stays anchored to the survey. Only image measurements
    # supported by a reversible patch track may pull the pose away from this prior.
    train = ids % 5 != 1
    held = ~train
    candidates = []
    for a, c in cameras.items():
        if n == a or a in TEST:
            continue
        axis = c["B"][:, 2] @ cam["B"][:, 2]
        baseline = np.linalg.norm(c["C"] - cam["C"])
        if axis < 0.36 or baseline < 0.06 or baseline > 3.5:
            continue
        overlap = np.intersect1d(visible[a][0], ids[train])
        if len(overlap) >= 15:
            candidates.append((len(overlap) * np.sqrt(baseline) * axis, a))
    local = sorted((p for p in candidates if abs(n - p[1]) <= 5), reverse=True)[:3]
    far = sorted((p for p in candidates if p not in local), reverse=True)
    neighbours = [p[1] for p in (local + far)[:5]]
    patches = {}
    for a in neighbours:
        aid, _, axy = visible[a]
        _, il, ir = np.intersect1d(aid, ids, return_indices=True)
        keep = train[ir]
        il = il[keep]
        ir = ir[keep]
        q = (axy[il] - 0.5).astype("f4")[:, None]
        p = (uv[ir] - 0.5).astype("f4")[:, None]
        f, status, err = cv.calcOpticalFlowPyrLK(
            grey(a),
            grey(n),
            q,
            p.copy(),
            winSize=(13, 13),
            maxLevel=2,
            flags=cv.OPTFLOW_USE_INITIAL_FLOW,
        )
        back, ok, _ = cv.calcOpticalFlowPyrLK(
            grey(n),
            grey(a),
            f,
            q.copy(),
            winSize=(13, 13),
            maxLevel=2,
            flags=cv.OPTFLOW_USE_INITIAL_FLOW,
        )
        take = (
            (status.ravel() > 0)
            & (ok.ravel() > 0)
            & (np.linalg.norm(back - q, axis=2).ravel() < 0.65)
            & (np.linalg.norm(f - p, axis=2).ravel() < 2.3)
            & (err.ravel() < 20)
        )
        for j, q1 in zip(ir[take], f[take, 0] + 0.5):
            patches.setdefault(j, []).append(q1)
    ids = np.array([i for i, ls in patches.items() if len(ls) >= 2], int)
    row0 = dict(
        n=n,
        basis=cam["B"].tolist(),
        center=cam["C"].tolist(),
        params=[cam["K"][0, 0], *cam["K"][:2, 2], cam["D"][0]],
        mirror=[],
    )
    if len(ids) < 15 or held.sum() < 10:
        return row0, dict(
            n=n, observations=len(ids), accepted=False, neighbours=neighbours
        )
    # Median across multiple independent reference images limits drifting repeat texture.
    pixels = np.array([np.median([uv[i], *patches[i]], axis=0) for i in ids])

    def adjusted(v):
        b = cv.Rodrigues(v[:3])[0] @ cam["B"]
        return dict(cam, B=b, C=cam["C"] + v[3:])

    def err(v):
        e = project(adjusted(v), w[ids])[0] - pixels
        return np.r_[e.ravel(), v[:3] / 0.003, v[3:] / 0.014]

    v = least_squares(err, np.zeros(6), loss="soft_l1", f_scale=0.75, max_nfev=28).x

    def held_err(c):
        return np.linalg.norm(project(c, w[held])[0] - uv[held], axis=1)

    before, after = held_err(cam), held_err(adjusted(v))
    score = lambda e: float(np.minimum(5, e).mean())
    accept = (
        score(after) < score(before)
        and np.median(after) <= np.median(before) + 0.035
        and np.linalg.norm(v[3:]) < 0.045
    )
    r = adjusted(v) if accept else cam
    return dict(row0, basis=r["B"].tolist(), center=r["C"].tolist()), dict(
        n=n,
        observations=len(ids),
        test_tracks=int(held.sum()),
        neighbours=neighbours,
        old_held_px=score(before),
        candidate_held_px=score(after),
        accepted=bool(accept),
        correction_m=float(np.linalg.norm(v[3:])),
        correction_deg=float(np.rad2deg(np.linalg.norm(v[:3]))),
    )


def main():
    s = Survey()
    cams = {n: s.camera(n) for n in range(69, 104) if n not in TEST}
    tracks = {n: s.tracks(n) for n in cams}
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda n: refine(s, n, tracks, cams), cams))
    rows = {r["n"]: r for r, _ in results}
    (NEW / "pose_rows.json").write_text(json.dumps(rows, indent=2))
    (DEST / "walkway_camera_refinement.json").write_text(
        json.dumps([v for _, v in results], indent=2)
    )
    print(sum(v["accepted"] for _, v in results), "accepted of", len(results))


if __name__ == "__main__":
    cv.setNumThreads(1)
    main()

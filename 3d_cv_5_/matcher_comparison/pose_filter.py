"""Refine each camera against 3D points triangulated without that camera."""

from collections import defaultdict
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from build import project, mirror_ok, points, matches
from match import triples


def adjust_cameras(method, rows, cams, excluded):
    obs = defaultdict(list)
    for ns in triples(rows):
        if excluded.intersection(ns):
            continue
        a, b, c = ns
        ab = matches(method, a, b)
        bc = dict(matches(method, b, c))
        ac = dict(matches(method, a, c))
        cycles = np.array(
            [(i, j, ac[i]) for i, j in ab if i in ac and bc.get(j) == ac[i]], int
        )
        if len(cycles) < 12:
            continue
        xy = [points(method, n)[ids] for n, ids in zip(ns, cycles.T)]
        q = [
            cv.undistortPoints(p[:, None], cams[n]["K"], cams[n]["D"]).reshape(-1, 2)
            for n, p in zip(ns, xy)
        ]
        masks = np.logical_and.reduce([mirror_ok(cams[n], p) for n, p in zip(ns, xy)])
        for k, n in enumerate(ns):
            i, j = (k + 1) % 3, (k + 2) % 3
            A, B = cams[ns[i]], cams[ns[j]]
            h = cv.triangulatePoints(A["P"], B["P"], q[i].T, q[j].T).T
            finite = (abs(h[:, 3]) > 1e-10) & masks
            w = h[finite, :3] / h[finite, 3, None]
            good = np.ones(len(w), bool)
            for s, l in enumerate(ns):
                pix, z = project(cams[l], w)
                good &= (
                    (
                        np.linalg.norm(pix - xy[s][finite], axis=1)
                        < (6.0 if s == k else 2.5)
                    )
                    & (z > 0.15)
                    & (z < 45)
                )
            u = w - A["C"]
            v = w - B["C"]
            good &= (u * v).sum(1) < np.cos(np.deg2rad(2)) * np.linalg.norm(
                u, axis=1
            ) * np.linalg.norm(v, axis=1)
            if good.any():
                obs[n].append((cycles[finite, k][good], w[good], xy[k][finite][good]))
    ns = sorted(obs)
    if len(ns) < 3:
        return cams, {}
    fixed = {
        ns[0],
        max(ns, key=lambda n: np.linalg.norm(cams[n]["C"] - cams[ns[0]]["C"])),
    }
    out = cams.copy()
    reports = {}
    for n in ns:
        if n in fixed:
            continue
        ids, world, xy = map(np.concatenate, zip(*obs[n]))
        cam = cams[n]
        uv, _ = project(cam, world)
        # Keep one independent 3D estimate per image feature, avoiding duplicate votes.
        order = np.argsort(np.linalg.norm(uv - xy, axis=1))
        _, indices = np.unique(ids[order], return_index=True)
        chosen = order[indices]
        ids, world, xy = ids[chosen], world[chosen], xy[chosen]
        test = ids % 5 == 0
        if (
            sum(test) < 10
            or sum(~test) < 32
            or len(np.unique((xy // 120).astype(int), axis=0)) < 6
        ):
            continue

        def pose(v):
            new = cam.copy()
            new["B"] = cam["B"] @ Rotation.from_rotvec(v[:3]).as_matrix()
            new["C"] = cam["C"] + v[3:]
            new["P"] = np.column_stack([new["B"].T, -new["B"].T @ new["C"]])
            return new

        def residual(v):
            pix, _ = project(pose(v), world[~test])
            return np.r_[(pix - xy[~test]).ravel(), v[:3] / 0.005, v[3:] / 0.025]

        step = least_squares(
            residual,
            np.zeros(6),
            loss="soft_l1",
            f_scale=1.2,
            bounds=(
                -np.array([0.012] * 3 + [0.05] * 3),
                np.array([0.012] * 3 + [0.05] * 3),
            ),
            max_nfev=18,
        ).x
        new = pose(step)
        before = np.linalg.norm(project(cam, world[test])[0] - xy[test], axis=1)
        after = np.linalg.norm(project(new, world[test])[0] - xy[test], axis=1)
        if np.median(after) + 0.04 < np.median(before) and np.quantile(
            after, 0.8
        ) <= np.quantile(before, 0.8):
            out[n] = new
            reports[n] = dict(
                center=new["C"].tolist(),
                basis=new["B"].tolist(),
                shift=float(np.linalg.norm(step[3:])),
                degrees=float(np.rad2deg(np.linalg.norm(step[:3]))),
                validation_features=int(test.sum()),
                before=float(np.median(before)),
                after=float(np.median(after)),
            )
    return out, reports

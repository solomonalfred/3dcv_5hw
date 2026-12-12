"""Resect reference cameras in a revisited room, then refine one common similarity."""

import sys
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from revisit import features, match, tracks
from reconstruct import data, number, rt, upper


def solve(label):
    src = data["source"]
    if label == "bath":
        group = np.flatnonzero(src == "upper_storey_5")
        reference = np.flatnonzero(
            (src == "upper_storey_0")
            & (
                ((number >= 685) & (number < 710))
                | ((number >= 784) & (number < 803))
                | (number >= 972)
            )
        )
        base, t, unit = upper
        scale_guess = 0.44
    else:
        group = np.flatnonzero((src == "lounge_1") & (number >= 450))
        reference = np.flatnonzero(
            (src == "primary")
            & (
                ((number >= 280) & (number < 350))
                | ((number >= 390) & (number < 450))
                | ((number >= 460) & (number <= 482))
            )
        )
        reference = reference[(number[reference] <= 318) | (number[reference] >= 444)]
        base, t, unit = np.eye(3), np.zeros(3), 1
        scale_guess = 0.8
    cv.setRNGSeed(74)
    points = {i: tracks(i, group) for i in group}
    obs = []
    candidates = []
    for j in reference:
        X = []
        uv = []
        # Multiple frames of the same feature provide one observation in frame j.
        table = {}
        for i in group:
            pairs = match(j, i)
            if len(pairs) < 6:
                continue
            u, v = pairs.T
            ok = np.isfinite(points[i][v]).all(axis=1)
            for k, p in zip(u[ok], points[i][v[ok]]):
                table.setdefault(k, []).append(p)
        if len(table) < 10:
            continue
        X = np.array([np.median(values, axis=0) for values in table.values()])
        uv = features(j)[1][list(table)].astype(float)
        ok, r, tr, inl = cv.solvePnPRansac(
            X,
            uv,
            np.eye(3),
            None,
            iterationsCount=1800,
            reprojectionError=0.005,
            flags=cv.SOLVEPNP_EPNP,
        )
        if not ok or len(inl) < 9:
            continue
        ids = inl.ravel()
        Rl = cv.Rodrigues(r)[0]
        cl = -Rl.T @ tr.ravel()
        world_rot = rt[j, :, :3] @ base
        world_center = (data["centers"][j] - t) @ base / unit
        align = world_rot.T @ Rl
        for sc in [scale_guess * 0.6, scale_guess, scale_guess * 1.65]:
            candidates.append(
                np.r_[
                    Rotation.from_matrix(align).as_rotvec(),
                    world_center - sc * (align @ cl),
                    np.log(sc),
                ]
            )
        obs.append((int(number[j]), X[ids], uv[ids], world_rot, world_center))
        print(label, number[j], len(ids), flush=True)
    if len(obs) < 3:
        raise ValueError("Not enough independently resected cameras")

    def residual(state, records):
        R = Rotation.from_rotvec(state[:3]).as_matrix()
        tr = state[3:6]
        s = np.exp(state[6])
        out = []
        for n, X, uv, Q, c in records:
            cam = (s * X @ R.T + tr - c) @ Q.T
            out.append((cam[:, :2] / np.maximum(0.05, cam[:, 2:]) - uv) * 680)
        return np.concatenate(out)

    np.savez(
        "/tmp/" + label + "_observations.npz",
        **{
            str(o[0]) + key: arr
            for o in obs
            for key, arr in zip(["X", "uv", "Q", "c"], o[1:])
        },
    )
    test = next((o for o in obs if o[0] == 306), obs[len(obs) // 2])
    train = [o for o in obs if o[0] != test[0]]

    def score(p):
        return np.minimum(np.linalg.norm(residual(p, train), axis=1), 14).mean()

    best = min(candidates, key=score)
    for cutoff in [18, 9, 5]:
        selected = []
        for o in train:
            mask = np.linalg.norm(residual(best, [o]), axis=1) < cutoff
            if mask.sum() >= 4:
                selected.append((o[0], o[1][mask], o[2][mask], o[3], o[4]))
        if len(selected) < 2:
            break
        best = least_squares(
            lambda p: residual(p, selected).ravel(), best, loss="soft_l1", f_scale=2
        ).x
    print(
        label,
        "scale",
        np.exp(best[-1]),
        "errors",
        [
            (o[0], round(np.median(np.linalg.norm(residual(best, [o]), axis=1)), 2))
            for o in obs
        ],
        "heldout",
        test[0],
        flush=True,
    )
    np.savez("/tmp/" + label + "_photo_tie.npz", state=best)


if __name__ == "__main__":
    solve(sys.argv[1])

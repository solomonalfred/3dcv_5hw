"""Find 3D tie points where the bathroom exit revisits the upstairs landing."""

from functools import lru_cache
import cv2 as cv
import numpy as np
from reconstruct import HERE, data, rt, number, upper
from facade import features


@lru_cache(120)
def index(i):
    idx = cv.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    idx.add([features(i)[2]])
    idx.train()
    return idx


def match(i, j):
    pairs = index(j).knnMatch(features(i)[2], k=2)
    return np.array(
        [(a.queryIdx, a.trainIdx) for a, b in pairs if a.distance < 0.74 * b.distance],
        dtype=int,
    ).reshape(-1, 2)


def tracks(i, group):
    desc = features(i)[1]
    result = np.full((len(desc), 3), np.nan)
    weights = np.zeros(len(desc))
    for j in group:
        if j == i or abs(number[i] - number[j]) > 5:
            continue
        pairs = match(i, j)
        if len(pairs) < 8:
            continue
        ids, other = pairs.T
        a, b = desc[ids], features(j)[1][other]
        q = cv.triangulatePoints(rt[i], rt[j], a.T, b.T).T
        p = q[:, :3] / q[:, 3:]
        keep = np.isfinite(p).all(axis=1)
        for k, r in [(i, a), (j, b)]:
            pc = p @ rt[k, :, :3].T + rt[k, :, 3]
            keep &= (pc[:, 2] > 0.03) & (
                np.linalg.norm(pc[:, :2] / pc[:, 2:] - r, axis=1) < 0.0015
            )
        v, w = p - data["centers"][i], p - data["centers"][j]
        angle = np.linalg.norm(np.cross(v, w), axis=1) / (
            np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1)
        )
        keep &= (angle > 0.018) & (angle > weights[ids])
        result[ids[keep]] = p[keep]
        weights[ids[keep]] = angle[keep]
    return result


def collect():
    cv.setRNGSeed(340)
    main = np.flatnonzero(
        (data["component"] == "upper_storey_0")
        & (((number >= 688) & (number <= 722)) | ((number >= 784) & (number <= 799)))
    )
    visit = np.flatnonzero(
        (number >= 959) & (number <= 969) & (data["component"] == "upper_storey_0")
    )
    points = {i: tracks(i, main if i in main else visit) for i in [*main, *visit]}
    src = []
    dst = []
    frames = []
    R, t, s = upper
    for j in visit:
        for i in main[::2]:
            pairs = match(j, i)
            if len(pairs) < 6:
                continue
            a, b = pairs.T
            p, q = points[j][a], points[i][b]
            ok = np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1)
            src.extend(p[ok])
            dst.extend((q[ok] - t) @ R / s)
            frames.extend([(number[j], number[i])] * ok.sum())
    return np.array(src), np.array(dst), np.array(frames)


def similarity(a, b):
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, d, vt = np.linalg.svd((b - cb).T @ (a - ca))
    sign = np.sign(np.linalg.det(u @ vt))
    u[:, -1] *= sign
    d[-1] *= sign
    rot = u @ vt
    scale = d.sum() / np.sum((a - ca) ** 2)
    return rot, cb - scale * rot @ ca, scale


if __name__ == "__main__":
    a, b, frames = collect()
    hold = frames[:, 0] == 966
    pool = np.flatnonzero(~hold)
    best = np.empty(0, int)
    rng = np.random.default_rng(42)
    for _ in range(5000):
        ids = rng.choice(pool, 3, replace=False)
        R, t, s = similarity(a[ids], b[ids])
        ok = pool[np.linalg.norm(a[pool] @ R.T * s + t - b[pool], axis=1) < 0.12]
        if len(ok) > len(best):
            best = ok
    R, t, s = similarity(a[best], b[best])
    err = np.linalg.norm(a @ R.T * s + t - b, axis=1)
    print(
        "ties",
        len(a),
        "training inliers",
        len(best),
        "median",
        np.median(err[best]),
        "scale",
        s,
        "hold",
        np.sum(hold & (err < 0.12)),
        hold.sum(),
        flush=True,
    )
    print("camera 955", data["centers"][np.where(number == 955)[0][0]] @ R.T * s + t)
    np.savez("/tmp/landing_revisit.npz", a=a, b=b, frames=frames, R=R, t=t, s=s)

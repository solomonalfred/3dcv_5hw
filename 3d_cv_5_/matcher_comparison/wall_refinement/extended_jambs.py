"""Constrain low-texture bedroom walls by a trim line triangulated in independent views."""

import json
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from common import WALLS, outside
from extended_views import CACHE, OUTDIR, cameras, view
from extended_mesh import project
from extended_survey import raster, visible
from pack_house import grid_mesh

LINES = {
    "green": {
        836: ((68, 71), (105, 72)),
        837: ((87, 68), (121, 69)),
        839: ((18, 68), (66, 69)),
        840: ((42, 43), (95, 52)),
        841: ((31, 22), (102, 39)),
    },
    "peach": {
        870: ((65, 179), (225, 185)),
        871: ((7, 198), (221, 202)),
        872: ((8, 150), (213, 149)),
        873: ((6, 174), (188, 162)),
        874: ((5, 184), (109, 173)),
        875: ((2, 156), (75, 153)),
        877: ((84, 126), (135, 121)),
    },
}
MASKS = {
    "green": {
        836: [(5, 14), (113, 33), (111, 64), (64, 65), (65, 129), (40, 118), (13, 128)],
        837: [
            (13, 15),
            (129, 31),
            (129, 64),
            (81, 64),
            (82, 135),
            (57, 122),
            (32, 133),
            (21, 145),
        ],
        839: [(1, 10), (68, 18), (73, 61), (14, 64), (16, 100), (3, 112)],
        840: [(1, 1), (107, 2), (103, 46), (35, 34), (37, 133), (4, 141)],
        841: [(3, 3), (29, 5), (21, 20), (35, 163), (5, 175)],
    },
    "peach": {
        870: [(55, 58), (224, 7), (237, 6), (237, 181), (110, 178), (59, 176)],
        871: [
            (2, 61),
            (236, 67),
            (235, 140),
            (217, 139),
            (217, 182),
            (238, 182),
            (238, 199),
            (2, 195),
        ],
        872: [
            (2, 2),
            (237, 2),
            (237, 82),
            (221, 82),
            (218, 129),
            (237, 128),
            (237, 147),
            (2, 149),
        ],
        873: [
            (2, 5),
            (236, 4),
            (237, 89),
            (194, 94),
            (194, 157),
            (179, 158),
            (180, 97),
            (151, 96),
            (152, 147),
            (170, 145),
            (170, 158),
            (2, 174),
        ],
        874: [
            (2, 13),
            (235, 68),
            (237, 109),
            (123, 110),
            (116, 117),
            (116, 169),
            (107, 170),
            (108, 111),
            (74, 109),
            (73, 158),
            (104, 160),
            (104, 172),
            (2, 184),
        ],
        875: [
            (5, 3),
            (157, 6),
            (232, 30),
            (236, 133),
            (177, 139),
            (177, 93),
            (94, 83),
            (90, 146),
            (75, 148),
            (78, 84),
            (47, 81),
            (46, 127),
            (76, 130),
            (75, 149),
            (3, 157),
        ],
    },
}


def raw(p, width):
    return (np.stack([p[..., 1], 239 - p[..., 0]], axis=-1) + 0.5) * (width / 320) - 0.5


def measure(job):
    rows = cameras(job, 960)
    vs = {n: view(n, rows[n], 960) for n in LINES[job]}
    planes = {}
    for n, (a, b) in LINES[job].items():
        v = vs[n]
        p, q = np.array(a), np.array(b)
        d = q - p
        perp = np.array([-d[1], d[0]], float) / np.linalg.norm(d)
        pts = p + np.linspace(0.05, 0.95, 70)[:, None] * d
        shifts = np.arange(-4, 4.05, 0.20)
        uv = raw(pts[:, None] + shifts[None, :, None] * perp, 960)
        gray = cv.cvtColor(v.image, cv.COLOR_BGR2GRAY).astype("f4")
        signal = cv.remap(gray, uv.astype("f4"), None, cv.INTER_LINEAR)
        grad = -np.gradient(signal, axis=1)
        if job == "peach":
            grad = np.abs(grad)
        # A long trim edge has one consistent normal offset across the row.
        mid = np.argmax(np.median(grad, axis=0) * np.exp(-0.5 * (shifts / 3.5) ** 2))
        window = np.flatnonzero(abs(shifts - shifts[mid]) < 1.6)
        k = window[np.argmax(grad[:, window], axis=1)]
        coords = raw(pts + shifts[k, None] * perp, 960)
        dirs = (np.c_[coords, np.ones(len(coords))] @ np.linalg.inv(v.K).T) @ v.R
        for _ in range(3):
            norm = np.linalg.svd(dirs, full_matrices=False)[2][-1]
            err = abs(dirs @ norm)
            dirs = dirs[err <= np.quantile(err, 0.88)]
        planes[n] = norm

    def solve(ns):
        normals = np.array([planes[n] for n in ns])
        centers = np.stack([vs[n].center for n in ns])
        # Solve the direction of the 3D line on the unit horizontal circle.
        direction = np.r_[
            np.linalg.svd(normals[:, :2], full_matrices=False)[2][-1], 0.0
        ]
        perp = np.r_[-direction[1], direction[0], 0.0]
        off, h = np.linalg.lstsq(
            np.c_[normals @ perp, normals[:, 2]], (centers * normals).sum(1), rcond=None
        )[0]
        return perp, off, h

    train = list(vs)
    normal, off, height = solve(train)
    held = []
    for n in train:
        vec, offset, z = solve([k for k in train if k != n])
        v = vs[n]
        pix = raw(np.asarray(LINES[job][n], float), 960)
        rays = (np.c_[pix, np.ones(2)] @ np.linalg.inv(v.K).T) @ v.R
        scale = (offset - v.center @ vec) / (rays @ vec)
        pt = v.center + scale[:, None] * rays
        pt[:, 2] = z
        _, depth = project(v, pt)
        held.append(
            float(
                np.median(
                    abs((pt - v.center) @ planes[n])
                    * v.K[0, 0]
                    / np.maximum(0.05, depth)
                )
            )
        )
    return normal, float(off), float(height), held, vs


def door_corners():
    marks = {
        836: ((67, 72), (108, 73)),
        837: ((85, 68), (125, 69)),
        839: ((15, 69), (68, 70)),
        840: ((38, 42), (99, 53)),
        841: ((29, 22), (108, 40)),
    }
    cs = cameras("green", 960)
    vs = {n: view(n, cs[n], 960) for n in marks}
    picks = {}
    for n, coords in marks.items():
        gray = cv.cvtColor(vs[n].image, cv.COLOR_BGR2GRAY)
        refs = []
        for uv in raw(np.array(coords, float), 960):
            x, y = np.rint(uv).astype(int)
            roi = np.zeros(gray.shape, "u1")
            roi[max(y - 12, 0) : y + 13, max(x - 12, 0) : x + 13] = 1
            q = cv.goodFeaturesToTrack(gray, 12, 0.06, 3, mask=roi)
            if q is not None:
                a = q[:, 0]
                idx = np.linalg.norm(a - uv, axis=1).argmin()
                uv = cv.cornerSubPix(
                    gray,
                    a[idx][None, None].copy(),
                    (3, 3),
                    (-1, -1),
                    (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 15, 0.02),
                )[0, 0]
            refs.append(uv)
        picks[n] = np.array(refs)

    def fitcorners(ns):
        def decode(x):
            return np.array([[x[0], x[1], x[4]], [x[2], x[3], x[4]]])

        def loss(x):
            return np.concatenate(
                [(project(vs[n], decode(x))[0] - picks[n]).ravel() for n in ns]
            )

        # Solve the two photographed endpoints at a common height with robust reprojection loss.
        init = []
        for j in (0, 1):
            mats = []
            rhs = []
            for n in ns:
                v = vs[n]
                ray = np.r_[picks[n][j], 1.0] @ np.linalg.inv(v.K).T @ v.R
                ray /= np.linalg.norm(ray)
                a = np.eye(3) - np.outer(ray, ray)
                mats.append(a)
                rhs.append(a @ v.center)
            init.append(np.linalg.solve(sum(mats), sum(rhs)))
        x = np.r_[init[0][:2], init[1][:2], (init[0][2] + init[1][2]) / 2]
        return decode(least_squares(loss, x, loss="soft_l1", f_scale=2.0).x)

    w = fitcorners(list(marks))
    delta = w[1] - w[0]
    normal = np.array([delta[1], -delta[0], 0.0])
    normal /= np.linalg.norm(normal)
    err = []
    for n in marks:
        other = fitcorners([k for k in marks if k != n])
        err.append(
            float(
                np.median(np.linalg.norm(project(vs[n], other)[0] - picks[n], axis=1))
            )
        )
    return normal, float(w[0] @ normal), float(w[0, 2]), err, vs


def run(job):
    normal, off, height, errors, vs = door_corners() if job == "green" else measure(job)
    meta = dict(
        normal=normal.tolist(), offset=off, height=height, leave_one_view_out_px=errors
    )
    print(job, meta, flush=True)
    if (
        np.median(errors) > (8 if job == "green" else 6)
        or max(errors) > 15
        or not 3.3 < height < 8
    ):
        return meta
    masks = {n: raster(poly, [], n, 960, 720) for n, poly in MASKS[job].items()}
    root = CACHE / "jambs"
    root.mkdir(exist_ok=True)
    counts = {}
    for n, mask in masks.items():
        v = vs[n]
        yy, xx = np.mgrid[1:719:3, 1:959:3]
        rays = (
            np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ np.linalg.inv(v.K).T
        ) @ v.R
        den = rays @ normal
        t = (off - v.center @ normal) / np.where(abs(den) > 0.04, den, np.inf)
        world = (v.center + rays * t[..., None]).reshape(-1, 3)
        ok = (mask[yy, xx] > 0) & (t > 0.3) & (t < 12) & (abs(den) > 0.17)
        ids = np.flatnonzero(ok.ravel() & (world[:, 2] > 3.18) & (world[:, 2] < 7.3))
        ff, ss = outside(world, ids[:, None].repeat(3, axis=1), WALLS)
        ids = ids[~(ff | ss)]
        w = world[ids]
        col = v.image[yy, xx]
        src = col.reshape(-1, 3)[ids]
        votes = np.zeros(len(ids), "u1")
        for m, mask2 in masks.items():
            if m == n or np.linalg.norm(vs[m].center - v.center) < 0.1:
                continue
            u, b, z, seen = visible(vs[m], w, mask2)
            source_error = vs[m].image[b, u].astype("i2") - src
            if seen.sum() < 45:
                continue
            gain = np.clip(np.median(source_error[seen], axis=0), -35, 35)
            diff = abs(source_error - gain).mean(1)
            votes += seen & (diff < 22)
        ok[:] = False
        ok.ravel()[ids[votes >= 2]] = True
        _, l, stats, _ = cv.connectedComponentsWithStats(ok.astype("u1"))
        a = stats[:, cv.CC_STAT_AREA]
        a[0] = 0
        ok = a[l] >= 20
        if ok.sum() > 30:
            np.savez_compressed(
                root / f"{job}_{n}.npz",
                w=world.reshape(*xx.shape, 3).astype("f4"),
                tex=col,
                good=ok,
                eye=v.center,
            )
            counts[str(n)] = int(ok.sum())
    print(job, "wall cells", counts, flush=True)
    return dict(meta, cells=counts)


def add(scene):
    root = CACHE / "jambs"
    stats = json.loads((OUTDIR / "interior_trim_lines.json").read_text())
    count = 0
    for job, s in stats.items():
        for n in s.get("cells", {}):
            with np.load(root / f"{job}_{n}.npz") as d:
                count += grid_mesh(
                    scene,
                    "Measured room trim / " + job + " " + n,
                    d["w"],
                    d["good"],
                    d["tex"],
                    d["eye"],
                )
    return count


if __name__ == "__main__":
    (OUTDIR / "interior_trim_lines.json").write_text(
        json.dumps({job: run(job) for job in LINES}, indent=2)
    )

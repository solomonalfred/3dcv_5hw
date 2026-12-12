"""Triangulate photographed apertures and reject observations through reflective surfaces."""

from itertools import combinations
import json

import cv2 as cv
import numpy as np
import pycolmap
from scipy.optimize import least_squares
from common import (
    CACHE_ROOT,
    DEST,
    ROOMS,
    WALLS,
    calibration,
    corrected_row,
    image,
    project,
    site_points,
)
from door_registration import WORK, coordinates, views
from mirrors import PICKS
from street_windows import PANELS


def rays(c, raw):
    p = cv.undistortPoints(
        np.asarray(raw, "f8").reshape(-1, 1, 2), c["K"], c["D"]
    ).reshape(-1, 2)
    return np.c_[p, np.ones(len(p))] @ c["B"].T


def intersect(c, raw, n, off):
    v = rays(c, raw)
    return c["C"] + v * ((off - c["C"] @ n) / (v @ n))[:, None]


def track(cams, obs):
    keys = list(obs)

    def point(ns):
        a = []
        b = []
        for n in ns:
            c = cams[n]
            v = rays(c, [obs[n]])[0]
            v /= np.linalg.norm(v)
            p = np.eye(3) - np.outer(v, v)
            a.append(p)
            b.append(p @ c["C"])
        return np.linalg.lstsq(np.sum(a, axis=0), np.sum(b, axis=0), rcond=None)[0]

    def errors(w, ns):
        return np.stack([project(cams[n], w[None])[0][0] - obs[n] for n in ns])

    best = None
    for ns in combinations(keys, 2):
        w = point(ns)
        if any(((w - cams[n]["C"]) @ cams[n]["B"])[2] < 0.1 for n in keys):
            continue
        e = np.linalg.norm(errors(w, keys), axis=1)
        good = e < 5.0
        score = (int(good.sum()), -np.minimum(e, 12).mean())
        if best is None or score > best[0]:
            best = (score, w, good)
    if best is None:
        raise ValueError("Track behind cameras")
    ids = [n for n, ok in zip(keys, best[2]) if ok]
    if len(ids) < 2:
        ids = keys
    return least_squares(
        lambda p: errors(p, ids).ravel(), best[1], loss="soft_l1", f_scale=1.5
    ).x


def fit_quad(cams, obs, keys):
    q = np.stack([track(cams, {n: obs[n][j] for n in keys}) for j in range(4)])
    center = q.mean(0)
    _, _, axes = np.linalg.svd(q - center)
    # A common plane with individually measured corners accommodates ornamental frames.
    uv = (q - center) @ axes[:2].T

    def corners(v):
        xy = v[3:].reshape(-1, 2)
        return center + xy @ axes[:2] + (v[0] + xy @ v[1:3])[:, None] * axes[2]

    def err(v):
        w = corners(v)
        return np.concatenate([(project(cams[n], w)[0] - obs[n]).ravel() for n in keys])

    return corners(
        least_squares(err, np.r_[np.zeros(3), uv.ravel()], loss="soft_l1", f_scale=2).x
    )


def photo_surface(key, cam, outer, holes, n, off, scale=2.0, validation=None):
    """Sample source pixels on a measured plane. The crop texture retains pixel alignment."""
    outer = np.asarray(outer) * scale
    x, y, width, height = cv.boundingRect(outer.astype("f4"))
    xx, yy = np.meshgrid(
        np.arange(max(0, x - 2), min(960, x + width + 2), 2),
        np.arange(max(0, y - 2), min(720, y + height + 2), 2),
    )
    raw = np.c_[xx.ravel(), yy.ravel()]
    w = intersect(cam, raw + 0.5, n, off)
    mask = np.zeros((720, 960), "u1")
    cv.fillPoly(mask, [np.rint(outer).astype("i4")], 1)
    for h in holes:
        cv.fillPoly(mask, [np.rint(np.asarray(h) * scale).astype("i4")], 0)
    ok = mask[yy, xx] > 0
    tex = image(cam["n"])[yy, xx].copy()
    if validation:
        ok &= validation(w, tex.reshape(-1, 3)).reshape(xx.shape)
    return dict(name=key, w=w.reshape(*xx.shape, 3), tex=tex, ok=ok, eye=cam["C"])


MIRRORS = ("Sitting room", "Green bedroom", "Peach bedroom")
# Actual inner edge of the glass, in 320x240 pixels. The ornate wood and items on the dresser are excluded.
APERTURES = [
    [
        (108, 147),
        (142, 147),
        (144, 153),
        (150, 157),
        (150, 178),
        (108, 182),
        (105, 175),
        (104, 165),
        (105, 155),
    ],
    [
        (77, 57),
        (116, 58),
        (117, 62),
        (114, 68),
        (118, 74),
        (122, 76),
        (121, 85),
        (82, 85),
        (79, 76),
    ],
    [(137, 52), (202, 48), (202, 100), (195, 106), (137, 110)],
]


def mirror_parts():
    panels = []
    models = {}
    for label, clicks, aperture in zip(MIRRORS, PICKS, APERTURES):
        meta = json.loads((WORK / "dense" / label / "result.json").read_text())
        model = pycolmap.Reconstruction(WORK / meta["model"])
        allcams = views(model, coordinates(model, label))
        cams = {}
        for n in clicks:
            c, b, k = allcams[n]
            f, cx, cy, rad = k.params
            row = dict(
                n=n,
                basis=b,
                center=c,
                mirror=[],
                params=[f * 960 / k.width, cx * 960 / k.width, cy * 960 / k.width, rad],
            )
            cams[n] = calibration(corrected_row(label, row))
        obs = {n: np.asarray(p) * 3 for n, p in clicks.items()}
        keys = list(cams)
        e = []
        for n in keys:
            q = fit_quad(cams, obs, [m for m in keys if m != n])
            e.extend(np.linalg.norm(project(cams[n], q)[0] - obs[n], axis=1))
        quad = fit_quad(cams, obs, keys)
        normal = np.linalg.svd(quad - quad.mean(0))[2][-1]
        ref = cams[keys[0]]
        normal *= np.sign((ref["C"] - quad.mean(0)) @ normal)
        off = normal @ quad.mean(0)
        poly = intersect(ref, np.asarray(aperture) * 3, normal, off)
        panels.append(
            photo_surface("mirror_" + label, ref, aperture, [], normal, off, 3)
        )
        models[label] = dict(
            normal=normal.tolist(),
            offset=float(off),
            boundary=poly.tolist(),
            source=keys[0],
            frames=keys,
            leave_one_out_median_px=float(np.median(e)),
            reflected_direction=(np.eye(3) - 2 * np.outer(normal, normal)).tolist(),
        )
    return panels, models


def upright_raw(p):
    p = np.asarray(p)
    return np.stack([p[..., 1], 270 - p[..., 0]], axis=-1) * 960 / 360


# Features on the two white mullions where they meet the sill, on distinct registered photographs.
SASH = {
    "upper_window": {
        272: [(188, 115), (210, 118)],
        273: [(132, 94), (151, 99)],
        274: [(134, 68), (151, 75)],
    },
    "lower_window": {
        272: [(213, 277), (236, 273)],
        273: [(148, 243), (166, 241)],
        274: [(133, 219), (150, 219)],
    },
}
# Glass contours in frame 274 including the arched transom and the three lower panes.
GLASS = {
    "upper_window": [
        [(123, 12), (129, 13), (146, 19), (157, 30), (162, 39), (152, 34), (124, 21)],
        [(123, 24), (131, 29), (131, 63), (123, 60)],
        [(136, 32), (148, 39), (148, 71), (136, 66)],
        [(154, 44), (161, 47), (161, 78), (154, 74)],
    ],
    "lower_window": [
        [(122, 144), (145, 148), (139, 157), (122, 156)],
        [(122, 162), (130, 163), (130, 215), (122, 216)],
        [(136, 167), (148, 170), (148, 216), (136, 216)],
        [(154, 174), (161, 171), (161, 216), (154, 216)],
    ],
}


def window_parts():
    cams = {r["n"]: calibration(r) for r in ROOMS["Front return"]}
    panels = []
    stats = {}
    for k, edges in SASH.items():
        obs = {n: upright_raw(p) for n, p in edges.items()}
        pts = [
            track(cams, {n: v[j] for n, v in obs.items() if n != 274}) for j in (0, 1)
        ]
        errors = np.linalg.norm(project(cams[274], np.array(pts))[0] - obs[274], axis=1)
        normal = np.r_[WALLS[k]["normal"], 0.0]
        # Joint reprojection fit with the measured facade direction fixed.
        t = np.r_[normal[1], -normal[0], 0.0]

        def xyz(v):
            return v[:1] * normal + v[1:3, None] * t + v[3:5, None] * [0, 0, 1]

        def err(v):
            return np.concatenate(
                [(project(cams[n], xyz(v))[0] - p).ravel() for n, p in obs.items()]
            )

        w = np.asarray(pts)
        opt = least_squares(
            err, np.r_[np.mean(w @ normal), w @ t, w[:, 2]], loss="soft_l1", f_scale=2.0
        )
        off = float(opt.x[0])
        aperture = PANELS[274][1 if k == "upper_window" else 2]
        pane = [upright_raw(p) for p in GLASS[k]]
        masks = {}
        for n, p in PANELS.items():
            mask = np.zeros((720, 960), "u1")
            cv.fillPoly(
                mask, [upright_raw(p[1 if k == "upper_window" else 2]).astype("i4")], 1
            )
            masks[n] = mask

        def visible(w, tex):
            votes = np.zeros(len(w), "i2")
            for n in (271, 272, 273, 275):
                uv, z = project(cams[n], w)
                x, y = np.rint(uv - 0.5).astype("i4").T
                seen = (z > 0) & (x >= 0) & (x < 960) & (y >= 0) & (y < 720)
                x = x.clip(0, 959)
                y = y.clip(0, 719)
                b, g, r = image(n)[y, x].astype("i2").T
                votes += seen & (masks[n][y, x] > 0) & (g < 1.12 * r + 3)
            b, g, r = tex.astype("i2").T
            return (votes >= 2) & (g < 1.12 * r + 3)

        p = photo_surface(
            "sash_" + k, cams[274], upright_raw(aperture), pane, normal, off, 1, visible
        )
        panels.append(p)
        bounds = []
        for j, h in enumerate(pane):
            panels.append(
                photo_surface(
                    f"glass_{k}_{j}", cams[274], h, [], normal, off, 1, visible
                )
            )
            bounds.append(intersect(cams[274], h, normal, off).tolist())
        stats[k] = dict(
            frames=list(obs),
            normal=normal.tolist(),
            offset=off,
            boundaries=bounds,
            control_frame=274,
            control_px=errors.tolist(),
        )
    return panels, stats

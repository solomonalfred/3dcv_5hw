"""Reconstruct the west elevation along the path from masked photographs and COLMAP tracks."""

import json
from itertools import combinations
import cv2 as cv
import numpy as np
from common import DEST, WALLS, image, project, calibration
from west_survey import AREA, TEST, Survey
from wall_consensus import grid
from pack_house import grid_mesh
from optics import rays

# Visible extent of the wall along the path, traced in photographs 256 pixels long.
# The boundaries stop at the corner drainpipe; they do not include the street-facing wing.
POLYS = {
    70: [(84, 0), (110, 0), (116, 151), (93, 147), (90, 110)],
    74: [(34, 0), (65, 0), (103, 126), (98, 139), (76, 132), (60, 84)],
    76: [(28, 0), (46, 0), (37, 189), (2, 191), (8, 73)],
    84: [(100, 0), (144, 0), (160, 160), (114, 150), (108, 106)],
    86: [(116, 0), (191, 0), (191, 150), (144, 146), (134, 131)],
    89: [(81, 2), (191, 0), (191, 105), (114, 118), (84, 102)],
    90: [(34, 2), (145, 0), (149, 144), (54, 129), (40, 98)],
    92: [(1, 1), (141, 1), (136, 122), (0, 128)],
    93: [(0, 0), (138, 0), (149, 190), (0, 194)],
    94: [(1, 0), (110, 0), (131, 197), (0, 203)],
    95: [(0, 1), (129, 0), (129, 255), (0, 255)],
    96: [(4, 0), (161, 0), (182, 255), (0, 255)],
    98: [(0, 0), (191, 0), (191, 255), (0, 255)],
    99: [(0, 0), (191, 0), (191, 255), (0, 255)],
    100: [(0, 0), (191, 0), (191, 255), (0, 255)],
    101: [(0, 0), (191, 0), (191, 255), (0, 255)],
    103: [(0, 0), (191, 0), (191, 255), (0, 255)],
}
# Window, air conditioner and fittings are handled as their own surfaces.
HOLES = {
    70: [[(99, 77), (105, 72), (105, 122), (99, 120)]],
    74: [[(63, 55), (69, 49), (76, 94), (70, 98)]],
    76: [[(20, 103), (29, 92), (28, 151), (19, 158)]],
    84: [
        [(124, 70), (135, 58), (141, 126), (130, 125)],
        [(111, 91), (120, 89), (122, 110), (113, 111)],
    ],
    86: [
        [(162, 55), (185, 31), (191, 114), (168, 118)],
        [(141, 78), (162, 71), (166, 99), (146, 102)],
    ],
    89: [[(104, 0), (146, 0), (148, 77), (107, 81)]],
    90: [[(58, 0), (94, 0), (98, 99), (59, 102)]],
    92: [[(7, 0), (62, 0), (61, 81), (8, 82)]],
    93: [[(0, 49), (59, 29), (60, 140), (0, 142)]],
    94: [[(0, 17), (14, 13), (14, 145), (0, 146)]],
    98: [
        [(31, 0), (171, 0), (174, 168), (30, 155)],
        [(0, 35), (19, 37), (19, 108), (0, 115)],
    ],
    99: [
        [(73, 0), (191, 0), (191, 170), (74, 150)],
        [(0, 0), (59, 0), (54, 84), (0, 87)],
    ],
    100: [
        [(90, 0), (191, 0), (191, 176), (91, 163)],
        [(0, 0), (51, 0), (47, 81), (0, 84)],
    ],
    101: [
        [(135, 0), (191, 0), (191, 177), (137, 168)],
        [(0, 0), (65, 0), (62, 56), (0, 67)],
    ],
}


def raw(n, poly):
    p = np.asarray(poly)
    if n in (74, 76):
        return p * 960 / 256
    return np.c_[p[:, 1], 192 - p[:, 0]] * 960 / 256


def mask(n):
    m = np.zeros((720, 960), "u1")
    cv.fillPoly(m, [np.rint(raw(n, POLYS[n])).astype("i4")], 1)
    for h in HOLES.get(n, []):
        cv.fillPoly(m, [np.rint(raw(n, h)).astype("i4")], 0)
    return cv.erode(m, np.ones((3, 3), "u1"))


def plaster(p):
    b, g, r = p.astype("i2").T
    return (r > b + 21) & (g > b + 10) & (r > g - 6) & (g > 0.71 * r) & (g > 48)


def fit(survey):
    by = {}
    for n in POLYS:
        ids, w, uv = survey.tracks(n)
        x, y = np.floor(uv).astype("i4").T
        x = x.clip(0, 959)
        y = y.clip(0, 719)
        ok = (mask(n)[y, x] > 0) & plaster(image(n)[y, x])
        for i, p in zip(ids[ok], w[ok]):
            track = survey.model.point3D(i)
            if track.track.length() >= 3 and track.error < 2.8:
                by[int(i)] = p
    ia = np.array(sorted(by))
    q = np.stack([by[i] for i in ia])
    # Deduplicate near-identical tracks on a patch of cracked plaster before RANSAC.
    _, unique = np.unique(np.floor(q / 0.042).astype("i4"), axis=0, return_index=True)
    q = q[unique]
    ia = ia[unique]
    test = ia % 5 == 1
    old = WALLS["west_side"]
    prior = np.asarray(old["normal"])
    sel = abs(q[:, :2] @ prior - old["offset"]) < 0.32
    train = q[~test & sel]
    check = q[test & sel]
    rng = np.random.default_rng(128)
    best = 0
    for _ in range(2200):
        a, b = train[rng.choice(len(train), 2, replace=False), :2]
        v = b - a
        length = np.linalg.norm(v)
        if length < 0.45:
            continue
        n = v[::-1] * [1, -1] / length
        if abs(n @ prior) < 0.94:
            continue
        dist = abs((train[:, :2] - a) @ n)
        ok = dist < 0.032
        if ok.sum() > best:
            best = ok.sum()
            keep = ok
    for _ in range(4):
        p = train[keep]
        c = np.median(p, axis=0)
        n = np.linalg.svd(p[:, :2] - p[:, :2].mean(0), full_matrices=False)[2][-1]
        n *= np.sign(n @ prior)
        off = np.median(p[:, :2] @ n)
        keep = abs(train[:, :2] @ n - off) < 0.032
    p = train[keep]
    free = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][-1]
    measured_angle = abs(np.degrees(np.arcsin(free[2])))
    check = check[abs(check[:, :2] @ prior - old["offset"]) < 0.075]
    med = lambda a: float(np.median(np.abs(a)))
    t = np.asarray(WALLS["west_front"]["normal"])[::-1] * [1, -1]
    ortho_off = np.median(p[:, :2] @ t)
    free_e = med(check[:, :2] @ n - off)
    ortho_e = med(check[:, :2] @ t - ortho_off)
    # Choose the squared corner only if held-back tracks support it within 3 mm of the free fit.
    square = ortho_e <= free_e + 0.003
    if square:
        n = t
        off = ortho_off
    return dict(
        name="walkway_stucco",
        normal=n.tolist(),
        offset=float(off),
        u=[-17, -1.45],
        z=[-0.16, 7.35],
        labels=["Side wall"],
        train_cells=len(p),
        independent_tracks=len(check),
        unconstrained_vertical_tilt_deg=float(measured_angle),
        held_median_m=med(check[:, :2] @ n - off),
        old_held_median_m=med(check[:, :2] @ prior - old["offset"]),
        perpendicular_to_front=bool(square),
        free_held_m=free_e,
        orthogonal_held_m=ortho_e,
        track_extent=np.quantile(p, [0.01, 0.99], axis=0).tolist(),
        front_side_angle_deg=float(
            np.degrees(np.arccos(n @ WALLS["west_front"]["normal"]))
        ),
    )


PITCH = 0.012


def build(s=None, area=AREA, stage="walkway", extended=False):
    if s is None:
        s = Survey()
    spec = fit(s)
    w = grid(spec, PITCH)
    h, k = w.shape[:2]
    points = w.reshape(-1, 3)
    print("New survey", spec, flush=True)
    cams = {n: s.camera(n) for n in range(69, 104)}
    measured = json.loads((area / "native.json").read_text())
    depths = {
        int(p["name"][6:11]): np.load(area / f"depth_{i:06}.npy", mmap_mode="r")
        for i, p in enumerate(measured["per_view"])
    }
    normals = np.array(spec["normal"])
    out = np.zeros((len(points), 3), "u1")
    usable = np.zeros(len(points), bool)
    depth_pass = np.zeros(len(points), bool)
    for start in range(0, len(points), 32000):
        q = points[start : start + 32000]
        sz = len(q)
        cols = []
        visible = []
        de = []
        quality = []
        cc = []
        ids = []
        for n in list(depths) if extended else POLYS:
            c = cams[n]
            uv, z = project(c, q)
            x, y = np.floor(np.nan_to_num(uv).clip(-1e5, 1e5)).astype("i4").T
            v = (z > 0.2) & (x > 0) & (x < 959) & (y > 0) & (y < 719)
            x = x.clip(0, 959)
            y = y.clip(0, 719)
            if n in POLYS:
                v &= mask(n)[y, x] > 0
            pix = image(n)[y, x]
            v &= plaster(pix)
            if not v.any():
                continue
            local = (q - c["C"]) @ c["B"]
            u = np.rint(
                local[:, :2] / np.maximum(0.05, z[:, None]) * c["K"][0, 0]
                + c["K"][:2, 2]
                - 0.5
            ).astype("i4")
            dd = depths[n][u[:, 1].clip(0, 719), u[:, 0].clip(0, 959)]
            front = abs((q[:, :2] - c["C"][:2]) @ normals) / np.maximum(
                0.01, np.linalg.norm(local, axis=1)
            )
            # A nearer surface along this ray occludes the plaster.
            v &= (front > 0.06) & ((dd == 0) | (dd > z - 0.08 - 0.02 * z))
            evidence = v & (abs(dd - z) < 0.025 + 0.015 * z)
            if n not in POLYS:
                v &= evidence
            cols.append(pix)
            visible.append(v)
            de.append(evidence)
            cc.append(c["C"])
            ids.append(n)
            quality.append(front / np.maximum(0.4, z))
        best = np.zeros(sz, "f4")
        tex = np.zeros((sz, 3), "u1")
        supported = np.zeros(sz, bool)
        for i, (rgb, v) in enumerate(zip(cols, visible)):
            vote = np.zeros(sz, "i2")
            depth_vote = de[i].astype("i2")
            for j in range(len(cols)):
                if i == j or np.linalg.norm(cc[i] - cc[j]) < 0.17:
                    continue
                ok = visible[j] & (abs(rgb.astype("i2") - cols[j]).mean(1) < 16.5)
                vote += ok
                depth_vote += ok & de[j]
            allowed = v & (
                ((vote >= 1) & (depth_vote >= 2))
                | ((vote >= 2) & (depth_vote >= 1))
                | (vote >= 3)
            )
            score = quality[i] * (1 + 0.17 * vote + 0.2 * depth_vote)
            pick = allowed & (score > best)
            tex[pick] = rgb[pick]
            best[pick] = score[pick]
            supported[pick] = depth_vote[pick] >= 1
        out[start : start + sz] = tex
        usable[start : start + sz] = best > 0
        depth_pass[start : start + sz] = supported
    valid = usable.reshape(h, k)
    _, labels, stats, _ = cv.connectedComponentsWithStats(valid.astype("u1"))
    a = stats[:, cv.CC_STAT_AREA]
    a[0] = 0
    valid = a[labels] >= 12
    spec["color_frames"] = list(depths) if extended else list(POLYS)
    spec["stereo_frames"] = list(depths)
    spec["pitch"] = PITCH
    spec["valid_samples"] = int(valid.sum())
    spec["depth_supported_samples"] = int((valid.ravel() & depth_pass).sum())
    spec["coverage_area_m2"] = float(valid.sum() * PITCH**2)
    spec["observed_extent"] = np.stack([w[valid].min(0), w[valid].max(0)]).tolist()
    np.savez_compressed(area / "wall.npz", tex=out.reshape(h, k, 3), valid=valid)
    (DEST / (stage + "_survey.json")).write_text(json.dumps(spec, indent=2))
    print(
        "Wall measured",
        spec["valid_samples"],
        spec["coverage_area_m2"],
        spec["observed_extent"],
        flush=True,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    build()

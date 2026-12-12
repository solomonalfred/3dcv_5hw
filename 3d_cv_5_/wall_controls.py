"""Estimate wall planes from corresponding architectural corners in calibrated views."""

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from reconstruct import data, rt, survey

# Raw landscape coordinates are measured on 480x360, upright portrait on 480x640.
SIDE = {
    76: (
        False,
        [(229, 185), (280, 191), (230, 280), (282, 278), (74, 357), (311, 313)],
    ),
    75: (
        False,
        [(235, 112), (288, 123), (231, 205), (281, 205), (76, 258), (303, 241)],
    ),
    80: (True, [(237, 161), (313, 177), (235, 295), (304, 297), (22, 367), (334, 342)]),
    81: (True, [(262, 139), (345, 152), (270, 282), (342, 279), (60, 379), (378, 321)]),
}
WING = {
    152: (
        True,
        [
            (253, 234),
            (323, 233),
            (254, 318),
            (327, 317),
            (259, 400),
            (325, 398),
            (259, 439),
            (325, 438),
            (447, 62),
        ],
    ),
    154: (
        True,
        [
            (173, 264),
            (240, 268),
            (168, 346),
            (239, 350),
            (168, 430),
            (234, 429),
            (167, 470),
            (233, 470),
            (355, 125),
        ],
    ),
    155: (
        True,
        [
            (269, 262),
            (337, 258),
            (271, 343),
            (342, 342),
            (279, 427),
            (344, 423),
            (280, 466),
            (346, 464),
            (453, 88),
        ],
    ),
}
BAY = {
    151: (True, [(166, 36), (229, 51), (165, 218), (231, 223), (172, 322), (239, 322)]),
    157: (
        True,
        [(280, 229), (332, 234), (280, 376), (341, 379), (291, 483), (355, 480)],
    ),
    158: (
        True,
        [(282, 230), (335, 234), (284, 377), (346, 378), (294, 483), (359, 481)],
    ),
    159: (
        True,
        [(365, 158), (424, 157), (376, 314), (439, 312), (392, 420), (461, 419)],
    ),
}


def raw(points, portrait):
    a = np.asarray(points, float)
    return np.column_stack([a[:, 1], 480 - a[:, 0]]) * 1.5 if portrait else a * 2


def rays(n, points, portrait):
    i = survey.index[n]
    K = data["K"][i].copy()
    K[:2] *= 960 / data["wh"][i, 0]
    uv = raw(points, portrait)
    unit = cv.undistortPoints(
        uv.reshape(-1, 1, 2), K, np.array([data["k1"][i], 0, 0, 0.0])
    ).reshape(-1, 2)
    return np.column_stack([unit, np.ones(len(unit))])


def fit_plane(reference, observations):
    i = survey.index[reference]
    portrait, points = observations[reference]
    a = rays(reference, points, portrait)
    views = []
    lhs, rhs = [], []
    for n, (portrait, points) in observations.items():
        if n == reference:
            continue
        j = survey.index[n]
        R = rt[j, :, :3] @ rt[i, :, :3].T
        t = rt[j, :, 3] - R @ rt[i, :, 3]
        b = rays(n, points, portrait)
        turned = a @ R.T
        lhs.append((np.cross(b, t)[:, :, None] * a[:, None, :]).reshape(-1, 3))
        rhs.append(-np.cross(b, turned).ravel())
        views.append((R, t, b))
    # Window jambs measure the plumb direction; a wall normal is perpendicular to it.
    from level import vertical

    up = (
        np.array([0.0, 0.0, 1.0])
        if data["component"][i] == "mesh"
        else vertical("facade_local")[0]
    )
    basis = np.linalg.svd((rt[i, :, :3] @ up).reshape(1, 3))[2][1:].T
    if data["component"][i]=="facades_1":
        # A horizontal sash and a vertical jamb define the facade orientation.
        # Fit the vanishing direction across all observed horizontal frame edges.
        line_planes=[]
        for n,(portrait,points) in observations.items():
            directions=rays(n,points,portrait)@rt[survey.index[n],:,:3]
            for left,right in [(0,1),(2,3),(4,5)]:
                normal=np.cross(directions[left],directions[right])
                line_planes.append(normal/np.linalg.norm(normal))
        horizontal_basis=np.linalg.svd(up.reshape(1,3))[2][1:].T
        axis=horizontal_basis@np.linalg.svd(np.array(line_planes)@horizontal_basis)[2][-1]
        basis=(rt[i,:,:3]@np.cross(up,axis)).reshape(3,1)
    dof=basis.shape[1]
    p = np.linalg.lstsq(np.concatenate(lhs) @ basis, np.concatenate(rhs), rcond=None)[0]

    # Jointly refine the image picks on the reference photograph with the plane.
    # This gives every photograph a residual, including the reference itself.
    def residual(state):
        normal = basis @ state[:dof]
        delta = state[dof:].reshape(-1, 2)
        corrected = a.copy()
        corrected[:, :2] += delta
        terms = list((680 * delta).ravel())
        for R, t, b in views:
            v = corrected @ R.T + (corrected @ normal)[:, None] * t
            terms.extend((v[:, :2] / v[:, 2:] - b[:, :2]).ravel() * 680)
        return terms

    state = least_squares(
        residual, np.r_[p, np.zeros(len(a) * 2)], loss="soft_l1", f_scale=2
    ).x
    p = basis @ state[:dof]
    err = np.linalg.norm(np.reshape(residual(state), (-1, 2)), axis=1)
    if np.min(a @ p) <= 0 or np.median(err) > 3:
        raise ValueError(
            f"Unstable plane for frame {reference}: {np.median(err):.1f} px"
        )
    normal = rt[i, :, :3].T @ p
    distance = 1 - p @ rt[i, :, 3]
    scale = np.linalg.norm(normal)
    return normal / scale, distance / scale, np.median(err)


if __name__ == "__main__":
    for n, obs in [(76, SIDE), (154, WING), (157, BAY)]:
        print(n, fit_plane(n, obs))

LEFT_BAY = {
    151: (True, [(53, 63), (95, 40), (45, 230), (90, 219), (39, 332), (84, 324)]),
    157: (
        True,
        [(190, 256), (222, 240), (175, 391), (216, 381), (161, 488), (207, 482)],
    ),
    158: (
        True,
        [(191, 256), (225, 239), (178, 392), (220, 381), (164, 488), (212, 481)],
    ),
    159: (
        True,
        [(270, 197), (303, 177), (266, 337), (305, 323), (265, 425), (306, 420)],
    ),
}
# Each outline is traced on its source view. Holes include open doorways and
# independently projecting surfaces such as the balcony in front of a wall.
PANELS = [
    (
        76,
        SIDE,
        76,
        False,
        [
            (89, 0),
            (199, 0),
            (318, 55),
            (319, 87),
            (298, 116),
            (321, 128),
            (284, 149),
            (282, 238),
            (310, 274),
            (307, 315),
            (76, 357),
        ],
        [],
    ),
    (
        76,
        SIDE,
        78,
        False,
        [
            (121, 22),
            (330, 130),
            (329, 156),
            (317, 174),
            (337, 192),
            (301, 219),
            (320, 256),
            (326, 356),
            (82, 356),
        ],
        [],
    ),
    (
        154,
        WING,
        154,
        True,
        [(143, 104), (352, 130), (372, 418), (186, 508), (115, 517), (126, 124)],
        [[(196, 162), (216, 164), (215, 198), (196, 197)]],
    ),
    (
        157,
        BAY,
        157,
        True,
        [(246, 47), (337, 60), (364, 481), (370, 638), (242, 638)],
        [[(294, 492), (350, 489), (359, 638), (297, 638)]],
    ),
    (
        157,
        BAY,
        151,
        True,
        [(121, 0), (265, 0), (285, 528), (119, 559)],
        [[(179, 331), (233, 329), (233, 459), (180, 465)]],
    ),
    (
        157,
        LEFT_BAY,
        157,
        True,
        [(182, 102), (240, 51), (238, 637), (118, 637)],
        [[(164, 494), (203, 488), (198, 639), (157, 639)]],
    ),
    (
        157,
        LEFT_BAY,
        151,
        True,
        [(1, 0), (118, 0), (117, 557), (1, 535)],
        [[(40, 339), (80, 334), (77, 464), (39, 466)]],
    ),
]


def measured_panels(group):
    from facade import project
    from reconstruct import frame, number
    from surface import patches

    results = []
    for ref, obs, n, portrait, outline, holes in PANELS:
        i = survey.index[n]
        if data["component"][i] != group:
            continue
        normal, distance, error = fit_plane(ref, obs)
        mask = np.zeros((720, 960), np.uint8)
        cv.fillPoly(mask, [raw(outline, portrait).astype(np.int32)], 1)
        for hole in holes:
            cv.fillPoly(mask, [raw(hole, portrait).astype(np.int32)], 0)
        yy, xx = np.nonzero(mask)
        uv = np.float64(np.column_stack([xx, yy]))
        K = data["K"][i].copy()
        K[:2] *= 960 / data["wh"][i, 0]
        nd = cv.undistortPoints(
            uv.reshape(-1, 1, 2), K, np.array([data["k1"][i], 0, 0, 0.0])
        ).reshape(-1, 2)
        direction = np.column_stack([nd, np.ones(len(nd))]) @ rt[i, :, :3]
        center = data["centers"][i]
        den = direction @ normal
        z = np.divide(
            distance - center @ normal,
            den,
            out=np.zeros_like(den),
            where=abs(den) > 1e-6,
        )
        pts = center + direction * z[:, None]
        image = frame(i)[0]
        reference = image[yy, xx].astype(np.int16)
        votes = np.zeros(len(z), np.uint8)
        ids = np.flatnonzero(
            (data["component"] == group) & (abs(number - n) < 14) & (number != n)
        )
        for j in ids:
            if np.linalg.norm(center - data["centers"][j]) < 0.04:
                continue
            dst, zj = project(j, pts)
            u, v = np.rint(np.clip(dst, -10000, 10000)).astype(int).T
            valid = (zj > 0.2) & (u >= 0) & (u < 960) & (v >= 0) & (v < 720)
            rgb = frame(j)[0][v.clip(0, 719), u.clip(0, 959)]
            votes += valid & (abs(reference - rgb).mean(axis=1) < 25)
        xyz = np.zeros((720, 960, 3), np.float32)
        depth = np.zeros((720, 960), np.float32)
        xyz[yy, xx] = pts
        depth[yy, xx] = z
        mask[yy, xx] = (votes >= 2) & (z > 0.3) & (z < 24)
        patch = patches(xyz, image[:, :, ::-1], mask.astype(bool), depth)
        if len(patch[2]):
            results.append((*patch, n))
            print(
                "Measured panel",
                n,
                "reprojection",
                round(error, 2),
                "triangles",
                len(patch[2]),
                flush=True,
            )
    return results

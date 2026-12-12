"""Similarity registration from surveyed door and window features; coordinates are Z-up."""

from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from level import BATH, vertical, rotation_to_up
from wall_controls import WING, BAY, LEFT_BAY, raw, rays, fit_plane
from reconstruct import rt, data, survey, upper
from room_alignment import green
from upper_survey import LANDMARKS

# Office jamb and floor threshold visible across the landing when leaving the bathroom.
OFFICE = {
    964: {"tr": (98, 110), "br": (103, 354)},
    965: {"tr": (183, 136), "br": (190, 399), "tl": (64, 136), "bl": (81, 399)},
    966: {"tr": (88, 116), "br": (103, 419)},
    967: {"tr": (48, 93), "br": (78, 471)},
}
OFFICE_WORLD = {
    "tr": LANDMARKS["oR"],
    "tl": LANDMARKS["oL"],
    "bl": LANDMARKS["oB"],
    "br": (0.81, 8.17, 3.43),
}


def triangulate(observations):
    return survey.point(
        [
            (n, *((1.5 if portrait else 2) * np.array(xy)), portrait)
            for n, portrait, xy in observations
        ]
    )


def projection(n, points):
    uv, z = survey.project(n, points)
    return uv * 960 / data["wh"][survey.index[n], 0], z


def pose(params, level):
    R = Rotation.from_rotvec([0, 0, params[0]]).as_matrix() @ level
    return R, params[1:4], np.exp(params[4])


@lru_cache(1)
def bath_transform():
    level = rotation_to_up(vertical("bathroom_local")[0], np.array([0.0, 0.0, 1.0]))
    # The doorway height measured from outside the bathroom sets a second scale reference.
    tops, bottoms = [
        triangulate([(n, p, xy[k]) for n, (p, xy) in BATH.items()]) for k in (0, 2)
    ]
    height = (level @ (tops - bottoms))[2]
    s0 = 2.10 / height
    tr = triangulate([(n, True, v["tr"]) for n, v in OFFICE.items() if n != 966])

    def residual(params, views, scale_prior=True):
        R, t, s = pose(params, level)
        errs = []
        for n in views:
            picks = OFFICE[n]
            world = np.array([OFFICE_WORLD[k] for k in picks])
            px, z = projection(n, (world - t) @ R / s)
            errs.extend((px - raw(list(picks.values()), True)).ravel())
            errs.extend(300 * np.minimum(0, z))
        if scale_prior:
            errs.append((height * s - 2.10) / 0.05)
        return errs

    fits = []
    for yaw in np.linspace(-np.pi, np.pi, 12, endpoint=False):
        R = Rotation.from_rotvec([0, 0, yaw]).as_matrix() @ level
        start = np.r_[yaw, np.array(OFFICE_WORLD["tr"]) - s0 * R @ tr, np.log(s0)]
        fit = least_squares(
            residual,
            start,
            args=([964, 965, 967],),
            loss="soft_l1",
            f_scale=3,
            bounds=(
                [-np.inf] * 4 + [np.log(s0 * 0.6)],
                [np.inf] * 4 + [np.log(s0 * 1.6)],
            ),
        )
        fits.append(fit)
    best = min(fits, key=lambda f: f.cost).x
    R, t, s = pose(best, level)

    def errors(n):
        points = np.array([OFFICE_WORLD[k] for k in OFFICE[n]])
        uv, _ = projection(n, (points - t) @ R / s)
        return np.linalg.norm(uv - raw(list(OFFICE[n].values()), True), axis=1)

    return R, t, s, errors(966)


@lru_cache(1)
def lounge_transform():
    from reconstruct import HERE

    with np.load(HERE / "lounge_observations.npz") as ties:
        obs = {
            n: tuple(ties[f"{n}{k}"] for k in ("X", "uv", "Q", "c"))
            for n in (285, 289, 306, 307)
        }

    def residual(params, n):
        X, uv, Q, c = obs[n]
        r = Rotation.from_rotvec(params[:3]).as_matrix()
        cam = (np.exp(params[6]) * X @ r.T + params[3:6] - c) @ Q.T
        return (cam[:, :2] / np.maximum(0.05, cam[:, 2:]) - uv) * 680

    # Initialize from a PnP resection in the lounge submap and refine across cameras.
    import cv2 as cv

    X, uv, Q, c = obs[307]
    ok, r, t = cv.solvePnP(X, uv, np.eye(3), None, flags=cv.SOLVEPNP_EPNP)
    if not ok:
        raise ValueError("Lounge resection failed")
    local = cv.Rodrigues(r)[0]
    R = Q.T @ local
    c_local = -local.T @ t.ravel()
    init = np.r_[
        Rotation.from_matrix(R).as_rotvec(), c - 0.6 * R @ c_local, np.log(0.6)
    ]
    fit = least_squares(
        lambda p: np.concatenate([residual(p, n).ravel() for n in (285, 289, 307)]),
        init,
        loss="soft_l1",
        f_scale=2,
    )
    p = fit.x
    return (
        Rotation.from_rotvec(p[:3]).as_matrix(),
        p[3:6],
        np.exp(p[6]),
        np.linalg.norm(residual(p, 306), axis=1),
    )


# Window headers in the central bay, seen through the curtains from the hall.
# Coordinates on the 720 x 960 upright photographs.
BAY_INSIDE = {
    286: [(365.5, 425), (397, 423)],
    287: [(394, 381.5), (430, 379)],
    288: [(524, 354), (561.5, 349)],
    305: [(528.5, 429.5), (584.5, 426)],
    306: [(402.5, 339.5), (456, 344.5)],
    307: [(261.5, 410), (313, 410.5)],
}
SILL_OUT = {
    152: [(254, 162), (320, 163)],
    154: [(176, 197), (240, 201)],
    155: [(267, 194), (330, 193)],
}
SILL_IN = {832: [(29.5, 252.5), (73, 227)], 833: [(27.5, 275), (81, 241)]}


def plane_landmarks(ref, observations, picks):
    normal, dist, _ = fit_plane(ref, observations)
    coordinates = []
    for n, pts in picks.items():
        i = survey.index[n]
        r = rays(n, pts, observations[n][0]) @ rt[i, :, :3]
        c = data["centers"][i]
        coordinates.append(c + r * ((dist - c @ normal) / (r @ normal))[:, None])
    return np.median(coordinates, axis=0)


@lru_cache(1)
def rear_transform():
    # Order is reversed when crossing the window and looking back from inside.
    bay = plane_landmarks(
        157, LEFT_BAY, {n: pts[:2] for n, (_, pts) in LEFT_BAY.items()}
    )[::-1]
    sill = plane_landmarks(154, WING, SILL_OUT)[::-1]
    level = rotation_to_up(vertical("facade_local")[0], np.array([0.0, 0.0, 1.0]))
    fixed = np.array(
        [
            survey.point(
                [(n, *pts[k], True) for n, pts in BAY_INSIDE.items() if n != 307]
            )
            for k in (0, 1)
        ]
    )
    gr, gt, gs = green
    nr = 832
    cam = (data["centers"][survey.index[nr]] - gt) @ gr / gs
    directions = rays(nr, SILL_IN[nr], False) @ rt[survey.index[nr], :, :3] @ gr
    sill_world = cam + directions * ((4.18 - cam[2]) / directions[:, 2])[:, None]
    local = np.vstack([bay, sill]) @ level.T
    target = np.vstack([fixed, sill_world])

    def residual(params):
        R, t, s = pose(params, level)
        return (np.vstack([bay, sill]) @ R.T * s + t - target).ravel()

    local_delta = local[2:].mean(axis=0) - local[:2].mean(axis=0)
    world_delta = target[2:].mean(axis=0) - target[:2].mean(axis=0)
    yaw = np.arctan2(world_delta[1], world_delta[0]) - np.arctan2(
        local_delta[1], local_delta[0]
    )
    scale = np.linalg.norm(world_delta) / np.linalg.norm(local_delta)
    start = np.r_[
        yaw,
        target.mean(0)
        - scale * Rotation.from_rotvec([0, 0, yaw]).as_matrix() @ local.mean(0),
        np.log(scale),
    ]
    initial = least_squares(residual, start, loss="soft_l1", f_scale=0.18).x

    # The green-room picks delimit the visible part of the sill at an oblique angle.
    # Its midpoint is a weaker control than the identifiable bay header.
    def photo_residual(state):
        R, t, s = pose(state, level)
        b = s * bay @ R.T + t
        w = s * sill @ R.T + t
        rows = []
        for n, p in BAY_INSIDE.items():
            if n == 307:
                continue
            px, z = projection(n, b)
            target = np.column_stack([np.array(p)[:, 1], 720 - np.array(p)[:, 0]])
            rows.extend((px - target).ravel())
        px, z = projection(832, w @ gr.T * gs + gt)
        delta = px - raw(SILL_IN[832], False)
        rows.extend(2 * delta.mean(axis=0))
        rows.extend(0.2 * (delta - delta.mean(axis=0)).ravel())
        rows.extend([(w[:, 2].mean() - 4.18) / 0.12, (state[0] - initial[0]) / 0.15])
        return rows

    span = np.array([0.8, 4, 4, 4, 0.65])
    R, t, s = pose(
        least_squares(
            photo_residual,
            initial,
            bounds=(initial - span, initial + span),
            loss="soft_l1",
            f_scale=3,
        ).x,
        level,
    )
    b = s * bay @ R.T + t
    w = s * sill @ R.T + t
    q, _ = projection(307, b)
    p = np.array(BAY_INSIDE[307])
    e1 = np.linalg.norm(q - np.column_stack([p[:, 1], 720 - p[:, 0]]), axis=1)
    q, _ = projection(833, w @ gr.T * gs + gt)
    e2 = np.linalg.norm(q - raw(SILL_IN[833], False), axis=1)
    return R, t, s, np.r_[e1, e2]


# Upright 240 x 320 entrance views from the landing; the near jamb is on
# the opposite side when approached from inside the room.
ENTRY = {
    926: [(148, 68), (162, 44), (154, 236), (170, 265)],
    927: [(119, 54), (147, 24), (122, 248), (147, 287)],
    928: [(121, 81), (166, 37)],
}


@lru_cache(2)
def threshold_transform(inside):
    if inside:
        corners = np.array(
            [
                triangulate([(n, p, xy[k]) for n, (p, xy) in BATH.items()])
                for k in range(4)
            ]
        )
        up = vertical("bathroom_local")[0]
        left, right = 0.04, 0.98
        y = 3.87
    else:
        corners = np.array(
            [
                survey.point(
                    [
                        (n, 3 * xy[k][0], 3 * xy[k][1], True)
                        for n, xy in ENTRY.items()
                        if k < len(xy)
                    ]
                )
                for k in range(4)
            ]
        )
        up = (corners[:2] - corners[2:]).mean(0)
        left, right = 0.98, 0.04
        y = 3.97
    up = up / np.linalg.norm(up)
    across = (corners[[1, 3]] - corners[[0, 2]]).mean(0) * np.sign(right - left)
    across -= up * (across @ up)
    across /= np.linalg.norm(across)
    rotation = np.stack([across, np.cross(up, across), up])
    scale = 2.10 / np.mean((corners[:2] - corners[2:]) @ up)
    offset = np.array([0.51, y, 4.48]) - scale * rotation @ corners.mean(0)
    return rotation, offset, scale


@lru_cache(1000)
def base_from_source(n):
    from room_alignment import transform_for

    i = survey.index[n]
    if data["component"][i] == "facades_1":
        return rear_transform()[:3]
    if 925 <= n <= 929:
        return threshold_transform(False)
    if 952 <= n <= 962 and data["source"][i] == "upper_storey_5":
        return threshold_transform(True)
    if data["source"][i] == "upper_storey_5" and 952 <= n <= 969:
        return bath_transform()[:3]
    if data["source"][i] == "lounge_1" and 450 <= n <= 459:
        return lounge_transform()[:3]
    if data["component"][i] == "upper_storey_0":
        R, t, s = transform_for(n)
        return R.T, -t @ R / s, 1 / s
    return np.eye(3), np.zeros(3), 1.0


@lru_cache(1000)
def world_from_source(n):
    from pose_refinement import correction

    rotation, translation, scale = base_from_source(n)
    delta, shift = correction(n)
    return delta @ rotation, delta @ translation + shift, scale

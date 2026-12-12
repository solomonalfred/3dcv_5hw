"""Align bedroom submaps to the same door openings seen from the upper landing."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from reconstruct import survey, upper
from green_survey import OBS as GREEN_OBSERVATIONS
from upper_survey import LANDMARKS

# Top left, top right and lower left corner on the jamb, viewed from the bedroom.
PEACH_OBSERVATIONS = [
    (877, True, [(312, 144), (414, 130), (313, 388)]),
    (879, True, [(192, 190), (294, 173), (206, 470)]),
    (881, True, [(112, 132), (248, 119), (125, 502)]),
    (882, True, [(116, 128), (280, 99), (145, 551)]),
    (912, False, [(210, 122), (254, 122), (207, 238)]),
    (918, True, [(68, 134), (161, 134), (81, 381)]),
    (921, True, [(119, 111), (269, 89), (148, 489)]),
]


def fit_room(observations, label, test):
    train = [o for o in observations if o[0] != test]
    local = np.array(
        [
            survey.point([(n, *pts[k], portrait) for n, portrait, pts in train])
            for k in range(3)
        ]
    )
    # The left jamb seen from a room is the right jamb seen from the landing.
    tl = np.array(LANDMARKS[label + "R"])
    tr = np.array(LANDMARKS[label + "L"])
    world = np.stack([tl, tr, [tl[0], tl[1], 3.43]])
    a, b = world.mean(axis=0), local.mean(axis=0)
    U, S, V = np.linalg.svd((local - b).T @ (world - a))
    D = np.diag([1.0, 1.0, np.linalg.det(U @ V)])
    rotation = U @ D @ V
    scale = np.sum(S * np.diag(D)) / np.sum((world - a) ** 2)
    shift = b - scale * rotation @ a

    def unpack(p):
        return Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6], np.exp(p[6])

    def residual(p, views):
        R, t, s = unpack(p)
        pts = world @ R.T * s + t
        rows = []
        for n, portrait, picks in views:
            i = survey.index[n]
            px, _ = survey.project(n, pts)
            px *= 960 / survey.data["wh"][i, 0]
            target = np.asarray(picks)
            if portrait:
                target = np.column_stack([target[:, 1], 720 - target[:, 0]])
            rows.extend((px - target).ravel())
        return np.array(rows)

    init = np.r_[Rotation.from_matrix(rotation).as_rotvec(), shift, np.log(scale)]
    result = least_squares(residual, init, args=(train,), loss="soft_l1", f_scale=3.0)
    check = residual(result.x, [o for o in observations if o[0] == test]).reshape(-1, 2)
    return unpack(result.x), np.linalg.norm(check, axis=1)


green, green_error = fit_room(GREEN_OBSERVATIONS, "g", 833)
peach_obs = [
    (n, p, (np.array(xy) * (1.5 if p else 2)).tolist())
    for n, p, xy in PEACH_OBSERVATIONS
]
peach, peach_error = fit_room(peach_obs, "p", 879)


def transform_for(n):
    if 805 <= n <= 853:
        return green
    if 854 <= n <= 891 or 896 <= n <= 927:
        return peach
    return upper


if __name__ == "__main__":
    from reconstruct import data

    for name, n, trans, error in [
        ("green", 838, green, green_error),
        ("peach", 876, peach, peach_error),
    ]:
        R, t, s = trans
        c = (data["centers"][survey.index[n]] - t) @ R / s
        print(name, "scale", s, "camera", c.round(2), "held-out errors", error.round(2))

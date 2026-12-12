"""Street-wing facade and window reveals traced on the calibrated 270 x 360 views."""

import numpy as np
from door_registration import WORK, coordinates, views, triang
import pycolmap
from scipy.optimize import least_squares
from door_registration import project

# The outer yellow wall, upper window and lower window. Openings are masked
# out of the plaster and receive their own depth estimate.
PANELS = {
    271: (
        [
            (86, 0),
            (236, 28),
            (266, 41),
            (269, 321),
            (245, 326),
            (175, 296),
            (154, 306),
            (151, 64),
        ],
        [(199, 55), (212, 49), (226, 49), (242, 54), (255, 67), (262, 114), (206, 108)],
        [(219, 182), (267, 181), (269, 281), (235, 284)],
    ),
    272: (
        [
            (78, 0),
            (209, 28),
            (259, 47),
            (269, 51),
            (269, 295),
            (226, 301),
            (200, 326),
            (138, 294),
            (132, 111),
        ],
        [(170, 63), (183, 59), (194, 59), (210, 65), (221, 73), (227, 122), (176, 114)],
        [(185, 184), (241, 184), (254, 275), (198, 280)],
    ),
    273: (
        [
            (85, 1),
            (107, 0),
            (189, 39),
            (226, 272),
            (204, 278),
            (193, 261),
            (162, 262),
            (155, 282),
            (135, 283),
            (106, 261),
            (89, 264),
        ],
        [(116, 37), (127, 33), (137, 35), (151, 42), (160, 54), (165, 104), (120, 90)],
        [(128, 161), (173, 165), (182, 242), (135, 247)],
    ),
    274: (
        [
            (85, 0),
            (152, 0),
            (201, 24),
            (204, 256),
            (179, 251),
            (173, 237),
            (141, 239),
            (139, 251),
            (125, 257),
            (100, 230),
            (80, 231),
        ],
        [(121, 5), (132, 2), (143, 6), (156, 15), (166, 31), (167, 82), (122, 63)],
        [(121, 136), (165, 143), (165, 220), (121, 221)],
    ),
    275: (
        [
            (130, 0),
            (253, 0),
            (264, 240),
            (238, 232),
            (222, 231),
            (209, 225),
            (194, 225),
            (192, 241),
            (175, 242),
            (149, 217),
            (130, 218),
        ],
        [(169, 0), (220, 0), (221, 57), (170, 38)],
        [(172, 118), (219, 123), (221, 206), (173, 207)],
    ),
}
PICKS = {
    271: [(207, 107), (260, 114), (222, 51), (236, 282), None],
    272: [(177, 113), (226, 121), (190, 59), (199, 279), (253, 275)],
    273: [(120, 89), (164, 104), (128, 34), (136, 246), (181, 242)],
    274: [(122, 62), (167, 82), (128, 3), (121, 221), (164, 220)],
    275: [(170, 38), (221, 57), None, (173, 206), (221, 205)],
}


def masks():
    def convert(points):
        return (np.array(points) * 183 / 270).tolist()

    result = {key: {} for key in ("east_front", "upper_window", "lower_window")}
    for n, (wall, upper, lower) in PANELS.items():
        result["east_front"][n] = (convert(wall), [convert(upper), convert(lower)])
        for k, poly in [("upper_window", upper), ("lower_window", lower)]:
            result[k][n] = (convert(poly), [])
    return result


def measured_windows(plaster):
    m = pycolmap.Reconstruction(WORK / "global/0")
    cams = views(m, coordinates(m, "Entrance"))
    observed = {
        n: [(np.array(p) * 2).tolist() if p else None for p in v]
        for n, v in PICKS.items()
    }
    pts = triang(cams, observed, skip=(274,))
    normal = np.array(plaster["normal"])
    tangent = normal[::-1] * [1, -1]
    result = {}
    for name, ids in [("upper_window", [0, 1]), ("lower_window", [3, 4])]:
        p = pts[ids]

        def world(v):
            return np.c_[v[1:3, None] * tangent + v[0] * normal, v[3:5]]

        def delta(v, frames):
            q = world(v)
            return np.stack(
                [
                    project(cams[n], q[j : j + 1])[0] - observed[n][k]
                    for n in frames
                    for j, k in enumerate(ids)
                    if observed[n][k] is not None
                ]
            )

        v0 = np.r_[plaster["offset"], p[:, :2] @ tangent, p[:, 2]]
        fit = least_squares(
            lambda v: delta(v, [271, 272, 273, 275]).ravel(),
            v0,
            loss="soft_l1",
            f_scale=1.5,
        )
        result[name] = dict(
            normal=normal.tolist(),
            offset=float(fit.x[0]),
            check_frame=274,
            check_px=np.linalg.norm(delta(fit.x, [274]), axis=1).tolist(),
        )
    return result

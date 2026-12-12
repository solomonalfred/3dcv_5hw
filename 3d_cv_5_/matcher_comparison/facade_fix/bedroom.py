"""Fit the upper bedroom to its landing doorway, parquet, and two street walls."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from patch_planes import plane_patch
from door_registration import WORK, coordinates, views, project
import pycolmap


def register_bedroom(planes):
    from room_alignment import PEACH_OBSERVATIONS
    from upper_survey import LANDMARKS

    m = pycolmap.Reconstruction(WORK / "global/0")
    cams = views(m, coordinates(m, "Peach bedroom"))
    a, b = LANDMARKS["pR"], LANDMARKS["pL"]
    target = np.array([a, b, [a[0], a[1], 3.43]])
    obs = {
        n: np.array(xy) * 1.125
        for n, portrait, xy in PEACH_OBSERVATIONS
        if portrait and n in cams
    }
    front = plane_patch(
        m,
        "Peach bedroom",
        {
            858: (148, 65, 175, 145),
            860: (90, 61, 121, 147),
            863: (87, 53, 124, 165),
            865: (2, 31, 43, 142),
        },
    )
    west = plane_patch(
        m,
        "Peach bedroom",
        {
            865: (61, 8, 219, 38),
            867: (56, 63, 191, 85),
            868: (10, 31, 154, 75),
            869: (0, 34, 92, 65),
        },
    )
    floor = plane_patch(
        m,
        "Peach bedroom",
        {
            854: (75, 194, 128, 255),
            858: (108, 249, 173, 280),
            860: (94, 269, 175, 297),
            863: (86, 268, 135, 297),
            865: (65, 229, 85, 275),
            867: (112, 261, 175, 297),
        },
    )

    normal = np.r_[planes["west_front"]["normal"], 0.0]
    nf = front[1] * np.sign(front[1] @ normal)
    nw = west[1] * np.sign(west[1][0])
    qf, qw = front[0], west[0]

    def tr(v):
        return np.exp(v[6]), Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6]

    def cost(v):
        s, r, t = tr(v)
        inv = (target - t) @ r / s
        uv = np.concatenate(
            [
                (project(cams[n], inv) - np.array(xy)).ravel()
                for n, xy in obs.items()
                if n != 879
            ]
        )
        q = s * r @ qf + t
        p_floor = s * r @ floor[0] + t
        return np.r_[
            uv,
            (p_floor[2] - 3.43) * 110,
            (r @ (floor[1] * np.sign(floor[1][2])) - [0, 0, 1]) * 75,
            (r @ nf - normal) * 160,
            (r @ nw - np.r_[planes["west_side"]["normal"], 0]) * 130,
            min(0, normal @ q - planes["west_front"]["offset"] - 0.08) * 160,
            min(
                0,
                (s * r @ qw + t)[:2] @ planes["west_side"]["normal"]
                - planes["west_side"]["offset"]
                - 0.24,
            )
            * 360,
        ]

    fit0 = least_squares(cost, np.zeros(7), loss="soft_l1", f_scale=3.0)
    s, r, t = tr(fit0.x)
    return dict(
        scale=s,
        rotation=r.tolist(),
        translation=t.tolist(),
        fit_plane_counts=[int(p[2]) for p in (front, west, floor)],
        held_out_frame=879,
        check_before_px=np.linalg.norm(
            project(cams[879], target) - obs[879], axis=1
        ).tolist(),
        check_after_px=np.linalg.norm(
            project(cams[879], (target - t) @ r / s) - obs[879], axis=1
        ).tolist(),
    )

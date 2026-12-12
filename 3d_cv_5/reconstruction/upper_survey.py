"""Register the landing/study SfM component to the stair and gallery; test frame 698."""

from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from survey import Survey

# 3D trim corners in the assembled house. The upper floor is at 3.43.
LANDMARKS = {
    "pL": (-1.63, 4.09, 5.585),
    "pR": (-1.63, 5.05, 5.585),
    "gL": (-1.63, 5.42, 5.585),
    "gR": (-1.63, 6.36, 5.585),
    "gfR": (-1.63, 6.36, 3.43),
    "NW": (-1.63, 8.17, 3.43),
    "oL": (-0.14, 8.17, 5.585),
    "oR": (0.81, 8.17, 5.585),
    "oB": (-0.14, 8.17, 3.43),
    "rail": (1.54, 7.05, 4.31),
    "newel": (3.47, 7.05, 4.41),
}
OBS = {
    694: (
        False,
        {
            "pL": (312, 302),
            "pR": (398, 283),
            "gL": (436, 273),
            "gR": (529, 252),
            "NW": (800, 452),
            "oL": (777, 170),
            "oR": (803, 137),
            "rail": (586, 463),
        },
    ),
    696: (
        False,
        {
            "pL": (268, 218),
            "pR": (358, 215),
            "gL": (395, 213),
            "gR": (492, 210),
            "NW": (704, 445),
            "oL": (726, 177),
            "oR": (751, 152),
            "oB": (721, 489),
            "rail": (487, 419),
            "newel": (218, 601),
        },
    ),
    698: (
        True,
        {
            "pL": (73, 187),
            "pR": (175, 196),
            "gL": (218, 199),
            "gR": (326, 210),
            "NW": (510, 486),
            "oL": (580, 205),
            "oR": (615, 175),
            "oB": (526, 531),
            "rail": (308, 427),
        },
    ),
    701: (
        True,
        {
            "gR": (124, 297),
            "gfR": (137, 594),
            "NW": (385, 580),
            "oL": (414, 268),
            "oR": (454, 223),
            "oB": (413, 639),
            "rail": (88, 613),
        },
    ),
}


def fit(model):
    import cv2

    s = Survey(model)

    def observed(n):
        portrait, obs = OBS[n]
        world = np.array([LANDMARKS[k] for k in obs], float)
        image = np.array(list(obs.values()), float)
        if portrait:
            image = np.column_stack([image[:, 1], 720 - image[:, 0]])
        return world, image

    rt, K, k, wh = s.camera(696)
    xyz, uv = observed(696)
    ok, rvec, tvec = cv2.solvePnP(
        xyz, uv * (wh[0] / 960), K, np.array([k, 0, 0, 0]), flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        raise ValueError("PnP initialization failed")
    R = rt[:, :3].T @ cv2.Rodrigues(rvec)[0]
    q = rt[:, :3].T @ (tvec.ravel() - rt[:, 3])

    def similarity(p):
        return Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6], np.exp(p[6])

    def residual(p, views):
        R, t, sc = similarity(p)
        rows = []
        for n in views:
            world, obs = observed(n)
            px, z = s.project(n, world @ R.T * sc + t)
            rows.extend(px * 960 / s.data["wh"][s.index[n], 0] - obs)
        return np.array(rows)

    train = [n for n in [694, 696, 701] if n in s.index]
    sol = least_squares(
        lambda p: residual(p, train).ravel(),
        np.r_[Rotation.from_matrix(R).as_rotvec(), q, 0.0],
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=500,
    )
    R, t, sc = similarity(sol.x)
    err = np.linalg.norm(residual(sol.x, [698]), axis=1)
    return s, R, t, sc, err


if __name__ == "__main__":
    import sys

    s, R, t, sc, err = fit(Path(sys.argv[1]))
    print("Frame 698 residuals, pixels at 960 px:", np.round(err, 1))
    print("Median:", round(float(np.median(err)), 2))
    centers = (s.data["centers"] - t) @ R / sc
    import json

    entries = {}
    for n in (696, 698):
        rt, K, k, wh = s.camera(n)
        rot = rt[:, :3] @ R
        camera = np.column_stack([rot, -rot @ centers[s.index[n]]])
        entries[str(n)] = {
            "frame": n,
            "Rt": camera.tolist(),
            "K": K.tolist(),
            "k1": float(k),
            "wh": wh.tolist(),
            "portrait": OBS[n][0],
        }
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(entries, indent=2) + "\n")

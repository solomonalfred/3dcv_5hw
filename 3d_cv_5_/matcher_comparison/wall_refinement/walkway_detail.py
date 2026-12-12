"""Preserve photographed sills, frames, foundation and gutter next to the straightened stucco."""

import json
import cv2 as cv
import numpy as np
from common import DEST, WALLS, image, project
from west_survey import AREA, Survey, photo_views
from walkway import raw
from optics import photo_surface, track
from scipy.optimize import least_squares
from fusion import fuse
from texturing import texture_mesh


def window(s, spec):
    cams = {n: s.camera(n) for n in (90, 92, 93, 97, 98)}
    # Ends of the center rail on the two panes, at its lower left and right.
    obs = {
        92: raw(92, [(32, 73.5), (40.5, 73.5), (58.5, 73)]),
        93: raw(93, [(22.5, 134), (35, 133.7), (54.2, 132.5)]),
        97: raw(97, [(12, 159), (31.5, 157.5), (74.5, 156)]),
        98: raw(98, [(86.5, 144.5), (107.5, 146), (159, 149)]),
    }
    # Independent control uses the unobscured right lower corner in image 97.
    train = [92, 93, 98]
    normal = np.r_[spec["normal"], 0.0]
    pts = [
        track(cams, {n: p[i] for n, p in obs.items() if n in train}) for i in range(3)
    ]
    p = np.asarray(pts)

    def world(v):
        tan = np.r_[normal[1], -normal[0], 0.0]
        return v[0] * normal + v[1:4, None] * tan + v[4:, None] * [0, 0, 1]

    def err(v):
        return np.concatenate(
            [(project(cams[n], world(v))[0] - obs[n]).ravel() for n in train]
        )

    t = np.r_[normal[1], -normal[0], 0.0]
    v = least_squares(
        err, np.r_[np.mean(p @ normal), p @ t, p[:, 2]], loss="soft_l1", f_scale=1.0
    ).x
    check = float(np.linalg.norm(project(cams[97], world(v))[0][-1] - obs[97][-1]))
    off = float(v[0])
    outer = raw(93, [(0, 51), (56.7, 39), (56.7, 136.9), (0, 140.2)])
    panes = [
        raw(93, q)
        for q in [
            [(6, 54), (56.1, 43), (56.4, 60), (5.5, 66)],
            [(8.4, 75), (24.5, 71.5), (22.5, 134), (3.8, 135)],
            [(36, 69), (54.5, 65.8), (54.2, 132.5), (35, 133.7)],
        ]
    ]
    panels = []
    if 0.0 < off - spec["offset"] < 0.35 and check < 8:
        panels.append(
            photo_surface("walkway_sash", cams[93], outer, panes, normal, off, 1)
        )
        panels.extend(
            photo_surface(f"walkway_glass_{i}", cams[93], q, [], normal, off, 1)
            for i, q in enumerate(panes)
        )
    return panels, dict(
        offset=off,
        control_px=check,
        train=train,
        control_frame=97,
        normal=normal.tolist(),
    )


def build(s=None, area=AREA, stage="walkway"):
    if s is None:
        s = Survey()
    gp = DEST / (stage + "_survey.json")
    spec = json.loads(gp.read_text())
    n = np.array(spec["normal"])
    views = photo_views(s)
    maps = []
    for i, v in enumerate(views):
        d = np.load(area / f"depth_{i:06}.npy")
        y, x = np.nonzero(d)
        w = (np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(v.K).T) * d[
            y, x, None
        ] @ v.R + v.center
        dist = w[:, :2] @ n - spec["offset"]
        valid = (
            (dist > -0.60)
            & (dist < 0.36)
            & (w[:, 1] > 1.45)
            & (w[:, 1] < 9.15)
            & (w[:, 2] > -0.24)
            & (w[:, 2] < 7.4)
        )
        d[y[~valid], x[~valid]] = 0
        maps.append(d)
    w, f, rgb, meta = fuse(views, maps, resolution=320, min_views=2)
    w, f, rgb, uv, atlas, _ = texture_mesh(w, f, rgb, views, maps, atlas_size=2048)
    np.savez(
        area / "detail.npz", w=w, f=f, rgb=rgb, uv=uv, atlas=np.frombuffer(atlas, "u1")
    )
    panels, win = window(s, spec)
    for p in panels:
        np.savez_compressed(area / (p["name"] + ".npz"), **p)
    spec["window"] = win
    spec["window_parts"] = [p["name"] for p in panels]
    spec["detail_voxel_m"] = meta["voxel_size"]
    gp.write_text(json.dumps(spec, indent=2))
    print("Walkway detail", len(f), win, spec["window_parts"])


if __name__ == "__main__":
    cv.setNumThreads(2)
    build()

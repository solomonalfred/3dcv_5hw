"""Triangulate actual mirror boundaries in the fresh SfM camera blocks."""

import json
import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
from mirrors import PICKS
from courtyard import rays_intersection
import pycolmap as pc


def measured(work):
    frames = []
    errors = []
    for label, obs in zip(["Sitting room", "Green bedroom", "Peach bedroom"], PICKS):
        meta = json.loads((work / "dense" / label / "result.json").read_text())
        model = pc.Reconstruction(work / meta["model"])
        ims = {int(im.name[6:11]): im for im in model.images.values()}
        views = [c for c in meta["cameras"] if c["n"] in ims]
        raw = np.array([ims[c["n"]].projection_center() for c in views])
        aligned = np.array([c["center"] for c in views])
        R = (
            Rotation.from_matrix(
                [
                    np.array(c["basis"])
                    @ ims[c["n"]].cam_from_world().rotation.matrix()
                    for c in views
                ]
            )
            .mean()
            .as_matrix()
        )
        d = pdist(raw)
        s = np.median(pdist(aligned)[d > 1.0e-5] / d[d > 1.0e-5])
        t = np.mean(aligned - s * raw @ R.T, axis=0)
        ns = sorted(set(obs) & ims.keys())
        if len(ns) < 3:
            continue

        def fit(keys):
            cs = []
            ds = []
            for n in keys:
                im = ims[n]
                cam = model.camera(im.camera_id)
                uv = np.array(obs[n]) * cam.width / 320
                ray = cam.cam_from_img(uv)
                cs.append(im.projection_center())
                ds.append(
                    np.column_stack([ray, np.ones(len(ray))])
                    @ im.cam_from_world().rotation.matrix()
                )
            v = rays_intersection(cs, ds)
            c = v.mean(0)
            axis = np.linalg.svd(v - c)[2][-1]
            return v - np.outer((v - c) @ axis, axis)

        n = ns[-1]
        im = ims[n]
        cam = model.camera(im.camera_id)
        err = np.median(
            np.linalg.norm(
                cam.img_from_cam(im.cam_from_world() * fit(ns[:-1])) * 960 / cam.width
                - 3 * np.array(obs[n]),
                axis=1,
            )
        )
        if err < 12:
            frames.append(s * fit(ns) @ R.T + t)
            errors.append(float(err))
    return frames, errors

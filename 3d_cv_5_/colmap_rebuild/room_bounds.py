"""Reconcile room scales with visible floors and the surveyed landing opening."""

import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from level import rotation_to_up
import pycolmap as pc


def floor_samples(meta, work, frames, region):
    model = pc.Reconstruction(work / meta["model"])
    ims = {int(im.name[6:11]): im for im in model.images.values()}
    cams = meta["cameras"]
    raw = np.array([ims[c["n"]].projection_center() for c in cams])
    site = np.array([c["center"] for c in cams])
    d = pdist(raw)
    scale = np.median(pdist(site)[d > 1.0e-6] / d[d > 1.0e-6])
    clouds = []
    for i, c in enumerate(cams):
        if c["n"] not in frames:
            continue
        depth = np.load(work / "dense" / meta["label"] / f"depth_{i:06}.npy")
        h, w = depth.shape
        y, x = np.nonzero(depth)
        l, r, top, bottom = region
        keep = (x > l * w) & (x < r * w) & (y > top * h) & (y < bottom * h)
        y, x = y[keep][::4], x[keep][::4]
        ray = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(c["K"]).T
        cloud = (ray * depth[y, x, None]) @ np.array(c["basis"]).T * scale + c["center"]
        clouds.append(cloud)
    points = np.vstack(clouds)
    # A finite-depth cluster on the marked parquet must support the plane.
    threshold = np.median(points[:, 2])
    mask = abs(points[:, 2] - threshold) < 0.22
    selected = points[mask]
    for _ in range(3):
        center = np.median(selected, axis=0)
        up = np.linalg.svd(selected - center, full_matrices=False)[2][-1]
        up *= np.sign(up[2])
        selected = points[abs((points - center) @ up) < 0.055]
    if up[2] < 0.90:
        raise ValueError("Unstable parquet fit")
    return center, up, ims, model


def adjust(meta, work):
    label = meta["label"]
    cams = {c["n"]: c for c in meta["cameras"]}
    if label == "Study":
        center, up, ims, m = floor_samples(
            meta, work, [715, 717, 720], (0.78, 0.93, 0.35, 0.64)
        )
        level = rotation_to_up(up, np.array([0.0, 0.0, 1.0]))
        # Inner top corners from the landing; their height above the parquet is surveyed.
        picks = {717: [(44, 46), (189, 50)], 718: [(38, 47), (172, 52)]}
        known = np.array([[-0.14, 8.17, 5.585], [0.81, 8.17, 5.585]])
        # Intersect rays with a horizontal plane of unknown local height.
        rays = []
        eyes = []
        for n, pts in picks.items():
            im = ims[n]
            cam = m.camera(im.camera_id)
            pts = np.array(pts)
            d = cam.cam_from_img(
                np.column_stack([pts[:, 1], 240 - pts[:, 0]]) * cam.width / 320
            )
            rays.append(
                np.column_stack([d, np.ones(len(d))])
                @ np.array(cams[n]["basis"]).T
                @ level.T
            )
            eyes.append(level @ cams[n]["center"])
        rays = np.array(rays)
        eyes = np.array(eyes)[:, None, :]
        height = (level @ center)[2]

        def params(v):
            R = Rotation.from_euler("z", v[0]).as_matrix()
            return R, np.r_[v[1:3], 3.43 - np.exp(v[3]) * height], np.exp(v[3])

        pivot = np.array(cams[715]["center"])
        scale = (pivot[2] - 3.43) / (pivot[2] - center[2])

        # Each ray is scaled by the same unknown; minimize angular reprojection.
        def photo(v):
            R, t, s = params(v)
            q = (known - t) @ R / s - eyes
            return (
                np.cross(q, rays)
                / np.maximum(0.05, np.linalg.norm(q, axis=2, keepdims=True))
            ).ravel()

        v = least_squares(
            photo,
            np.r_[0.0, (pivot - scale * level @ pivot)[:2], np.log(scale)],
            bounds=([-1.0, -10, -10, np.log(0.15)], [1.0, 10, 10, np.log(1.6)]),
        ).x
        R, t, s = params(v)
        R = R @ level
        # Held-out upper right corner on the preceding photo.
        n = 716
        im = ims[n]
        cam = m.camera(im.camera_id)
        q = ((known[1] - t) @ R / s - np.array(cams[n]["center"])) @ np.array(
            cams[n]["basis"]
        )
        uv = cam.img_from_cam(q) * 320 / cam.width
        err = np.linalg.norm(uv - [19, 240 - 186])
        print("OFFICE scale", s, "held-out corner (320px)", err, flush=True)
        return R, t, s
    if label == "Living room":
        center, up, _, _ = floor_samples(
            meta, work, [386, 388], (0.91, 0.98, 0.37, 0.70)
        )
        R = rotation_to_up(up, np.array([0.0, 0.0, 1.0]))
        pivot = np.array(cams[min(cams)]["center"])
        # Use the median registered eye height and retain the entry location in plan.
        eyes = np.array([c["center"] for c in cams.values()])
        scale = np.median(eyes[:, 2]) / np.median((eyes - center) @ up)
        offset = pivot - scale * R @ pivot
        offset[2] = -scale * (R @ center)[2]
        return R, offset, scale
    return np.eye(3), np.zeros(3), 1.0


def clip(label, points, faces):
    # Room-side faces only. Neighbouring gallery observations cover the far side of the jamb.
    x, y, z = points.T
    keep = np.ones(len(points), bool)
    upper = {
        "Green bedroom",
        "Peach bedroom",
        "Study",
        "Bathroom",
        "Bathroom window",
        "Landing",
    }
    lower = {"Living room", "Sitting room", "Dining area", "Hall", "Kitchen"}
    if label in upper:
        keep &= (z > 3.18) & (z < 7.3)
    if label in lower:
        keep &= (z > -0.35) & (z < 3.6)
    if label in {"Green bedroom", "Peach bedroom"}:
        keep &= x < -1.33
    if label in {"Bathroom", "Bathroom window"}:
        keep &= y < 4.22
    if label == "Study":
        keep &= y > 7.92
    return faces[keep[faces].all(axis=1)]

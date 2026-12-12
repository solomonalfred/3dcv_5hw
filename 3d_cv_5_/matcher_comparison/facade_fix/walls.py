"""Estimate exterior half-planes from registered photographic tracks in wall regions."""

import numpy as np
from door_registration import WORK, coordinates
import pycolmap

# Rectangles on upright photographs with a 244 px long edge, except landscape
# frame 76 whose long edge is 250. They select textured masonry and window trim.
REGIONS = {
    "porch": {
        19: [(3, 43, 29, 129), (102, 57, 179, 128)],
        24: [(65, 20, 167, 134)],
        30: [(77, 23, 176, 139)],
        275: [(12, 50, 82, 185)],
    },
    "west_front": {76: [(53, 42, 145, 145)], 81: [(30, 26, 132, 126)]},
    "east_front": {
        273: [(72, 40, 104, 144), (69, 102, 120, 168)],
        274: [(65, 28, 101, 144), (76, 87, 111, 161)],
        275: [(103, 46, 141, 148), (111, 75, 154, 143)],
    },
    "west_side": {93: [(5, 35, 131, 170)], 98: [(10, 30, 173, 210)]},
}


def camera_pixels(cam, basis, values, n):
    wide = 250 if n == 76 else 244
    u, v = (values * wide / cam.width).T
    h = cam.height * wide / cam.width
    if abs(basis[2, 0]) > abs(basis[2, 1]):
        return np.c_[h - v, u] if basis[2, 0] < 0 else np.c_[v, wide - u]
    return np.c_[u, v] if basis[2, 1] < 0 else np.c_[wide - u, h - v]


def fit_wall(model, tr, regions, direction):
    s, r, t = tr
    rays = {int(im.name[6:11]): im for im in model.images.values()}
    ids = set()
    by = {}
    for n, rectangles in regions.items():
        im = rays[n]
        cam = model.camera(im.camera_id)
        pts = [p for p in im.points2D if p.has_point3D()]
        uv = camera_pixels(
            cam,
            r @ im.cam_from_world().rotation.matrix().T,
            np.array([p.xy for p in pts]),
            n,
        )
        chosen = np.zeros(len(pts), bool)
        for x, y, X, Y in rectangles:
            chosen |= (
                (uv[:, 0] >= x) & (uv[:, 0] <= X) & (uv[:, 1] >= y) & (uv[:, 1] <= Y)
            )
        curr = {p.point3D_id for p, ok in zip(pts, chosen) if ok}
        ids.update(curr)
        by[n] = curr
    xyz = np.array([model.point3D(i).xyz for i in sorted(ids)]) @ r.T * s + t
    xy = xyz[:, :2]
    rng = np.random.default_rng(42)
    best = None
    score = 0
    direction = np.array(direction, dtype=float)
    for _ in range(2500):
        pair = xy[rng.choice(len(xy), 2, replace=False)]
        d = pair[1] - pair[0]
        axis = np.array([-d[1], d[0]])
        if np.linalg.norm(axis) < 0.22:
            continue
        axis /= np.linalg.norm(axis)
        if abs(axis @ direction) < 0.93:
            continue
        dist = xy @ axis - pair[0] @ axis
        votes = (abs(dist) < 0.065).sum()
        if votes > score:
            best = abs(dist) < 0.065
            score = votes
    if best is None:
        raise ValueError("Insufficient tracks for plane")
    for _ in range(3):
        q = xy[best]
        c = q.mean(0)
        axis = np.linalg.svd(q - c, full_matrices=False)[2][-1]
        axis *= np.sign(axis @ direction)
        off = np.median(q @ axis)
        dist = xy @ axis - off
        best = abs(dist) < 0.065
    inliers = np.array(sorted(ids))[best]
    return dict(
        normal=axis.tolist(),
        offset=float(off),
        inliers=len(q),
        median_deviation=float(np.median(abs(dist[best]))),
        observations={n: len(set(inliers) & pts) for n, pts in by.items()},
        extent=np.quantile(xyz[best], [0.02, 0.98], axis=0).tolist(),
    )


def fit():
    ext = pycolmap.Reconstruction(WORK / "global/0")
    tr = coordinates(ext, "Entrance")
    walls = {
        k: fit_wall(ext, tr, boxes, [1, 0] if k == "west_side" else [0, 1])
        for k, boxes in REGIONS.items()
    }
    # A ray to the visible vertical corner intersects its measured front plane.
    # Pixel coordinates below are on upright 225 x 300 photographs.
    edges = {
        "porch_left": ("porch", {24: (69, 170), 30: (80, 183)}),
        "porch_right": ("porch", {273: (70, 170), 274: (65, 210), 275: (111, 210)}),
        "east_corner": (
            "east_front",
            {273: (194, 236), 274: (171, 222), 275: (220, 204)},
        ),
    }
    ims = {int(im.name[6:11]): im for im in ext.images.values()}
    scale, rotation, t = tr
    for name, (plane, picks) in edges.items():
        w = walls[plane]
        normal = np.array(w["normal"])
        xy = []
        for n, (x, y) in picks.items():
            im = ims[n]
            cam = ext.camera(im.camera_id)
            c = scale * rotation @ im.projection_center() + t
            ray = (
                rotation
                @ im.cam_from_world().rotation.matrix().T
                @ np.r_[cam.cam_from_img(np.array([y, 225 - x]) * cam.width / 300), 1.0]
            )
            xy.append(
                c[:2] + ray[:2] * (w["offset"] - c[:2] @ normal) / (ray[:2] @ normal)
            )
        walls[name] = dict(
            xy=np.median(xy, axis=0).tolist(),
            per_frame={n: q.tolist() for n, q in zip(picks, xy)},
        )
    from gable import measure

    walls["upper_gable"] = measure(ext, tr)
    return walls


if __name__ == "__main__":
    import json

    print(json.dumps(fit(), indent=1))

"""Cross-register the two bathroom camera blocks using the photographed floor mat."""

import numpy as np
from scipy.spatial.transform import Rotation
from level import rotation_to_up


def alignment(model):
    ims = {int(im.name[6:11]): im for im in model.images.values()}
    # Upright 480 x 640 images. Sample the unobstructed tiled floor, including the thin mat.
    polygons = {
        937: [
            (130, 449),
            (271, 417),
            (323, 440),
            (399, 475),
            (460, 503),
            (437, 625),
            (112, 628),
        ],
        938: [
            (107, 451),
            (219, 421),
            (315, 403),
            (375, 435),
            (457, 489),
            (449, 629),
            (96, 626),
        ],
    }
    import cv2 as cv

    ids = set()
    for n, outline in polygons.items():
        im = ims[n]
        cam = model.camera(im.camera_id)
        poly = np.array(outline, dtype="f4")
        for p in im.points2D:
            if not p.has_point3D():
                continue
            u, v = p.xy * 640 / cam.width
            if cv.pointPolygonTest(poly, (480 - v, u), False) >= 0:
                ids.add(p.point3D_id)
    cloud = np.array([model.point3D(i).xyz for i in ids])
    if len(cloud) < 15:
        raise ValueError("Insufficient floor observations")
    rng = np.random.default_rng(16)
    best = 0
    tolerance = 0.005 * np.linalg.norm(np.ptp(cloud, axis=0))
    for _ in range(500):
        a, b, c = cloud[rng.choice(len(cloud), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        normal /= max(np.linalg.norm(normal), 1.0e-12)
        mask = abs((cloud - a) @ normal) < tolerance
        if mask.sum() > best:
            best = mask.sum()
            selected = cloud[mask]
    center = selected.mean(0)
    up = np.linalg.svd(selected - center, full_matrices=False)[2][-1]
    up *= np.sign((ims[938].projection_center() - center) @ up)
    leveling = rotation_to_up(up, np.array([0.0, 0.0, 1.0]))

    def floor(n, pts):
        im = ims[n]
        cam = model.camera(im.camera_id)
        pts = np.array(pts)
        dirs = cam.cam_from_img(
            np.column_stack([pts[:, 1], 480 - pts[:, 0]]) * cam.width / 640
        )
        dirs = (
            np.column_stack([dirs, np.ones(len(dirs))])
            @ im.cam_from_world().rotation.matrix()
        )
        c = im.projection_center()
        return c + dirs * (((center - c) @ up) / (dirs @ up))[:, None]

    local = np.mean(
        [floor(937, [(376, 539), (451, 611)]), floor(938, [(364, 544), (449, 627)])],
        axis=0,
    )
    # Opposite view: intersect the same two mat corners with the threshold floor.
    from surfaces import work, pc
    import json

    room = json.loads((work / "dense/Bathroom/result.json").read_text())
    registered = {c["n"]: c for c in room["cameras"]}
    base = pc.Reconstruction(work / room["model"])
    cameras = {
        int(im.name[6:11]): base.camera(im.camera_id) for im in base.images.values()
    }

    def target(n, pts):
        c = registered[n]
        cam = cameras[n]
        eye = np.array(c["center"])
        rays = cam.cam_from_img(np.array(pts) * cam.width / 480)
        dirs = np.column_stack([rays, np.ones(len(rays))]) @ np.array(c["basis"]).T
        return eye + dirs * ((3.43 - eye[2]) / dirs[:, 2])[:, None]

    dest = np.mean(
        [target(956, [(282, 332), (286, 277)]), target(953, [(223, 348), (233, 294)])],
        axis=0,
    )
    a = np.diff(local @ leveling.T, axis=0)[0]
    b = np.diff(dest, axis=0)[0]
    yaw = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])
    R = Rotation.from_euler("z", yaw).as_matrix() @ leveling
    s = np.linalg.norm(b) / np.linalg.norm(a)
    t = dest.mean(0) - s * R @ local.mean(0)
    # Independent view: the same near mat corner occurs low in frame 939.
    check = s * floor(939, [(350, 607)]) @ R.T + t
    print(
        "MAT floor points",
        best,
        len(cloud),
        "check 939",
        np.linalg.norm(check - dest[0]),
        flush=True,
    )
    # The base of the mop bucket provides a second check on the far side of the mat.
    bucket = s * floor(940, [(462, 493)]) @ R.T + t
    print(
        "MAT bucket",
        bucket,
        target(955, [(33, 351)]),
        "eye",
        s * R @ ims[938].projection_center() + t,
        flush=True,
    )
    return R, t, s, [float(np.linalg.norm(check - dest[0])), None]

"""Measure the narrower upper street frontage at the visible porch roof junction."""

import numpy as np


def measure(model, similarity):
    s, rot, t = similarity
    ims = {int(im.name[6:11]): im for im in model.images.values()}

    def ray(n, xy):
        im = ims[n]
        cam = model.camera(im.camera_id)
        u, v = xy
        pixel = np.array([v, 540 - u] if n not in (3, 4) else [u, v])
        d = (
            rot
            @ im.cam_from_world().rotation.matrix().T
            @ np.r_[cam.cam_from_img(pixel * cam.width / 720), 1.0]
        )
        return s * rot @ im.projection_center() + t, d / np.linalg.norm(d)

    # A unique point where the sloping roof strip terminates at the right corner.
    junction = {
        0: (394.5, 315),
        3: (414.5, 201),
        4: (460, 221),
        6: (389, 105),
        7: (339, 101.5),
    }
    normals = []
    rhs = []
    for n, pixel in junction.items():
        if n == 6:
            continue
        c, d = ray(n, pixel)
        plane = np.eye(3) - np.outer(d, d)
        normals.append(plane)
        rhs.append(plane @ c)
    point = np.linalg.solve(np.sum(normals, axis=0), np.sum(rhs, axis=0))
    im = ims[6]
    cam = model.camera(im.camera_id)
    check = (
        cam.img_from_cam(im.cam_from_world() * ((point - t) @ rot / s))
        * 720
        / cam.width
    )
    err = np.linalg.norm(np.array([540 - check[1], check[0]]) - junction[6])
    # The upper ends of the two eaves have equal height. Each pair of rays
    # constrains the horizontal direction of the photographed gable face.
    ends = {
        0: ((180, 210), (396, 211)),
        3: ((212, 52), (432, 95)),
        4: ((246, 117), (461, 117)),
    }
    lines = []
    for n, (a, b) in ends.items():
        line = np.cross(ray(n, a)[1], ray(n, b)[1])[:2]
        lines.append(line / np.linalg.norm(line))
    tangent = np.linalg.svd(lines)[2][-1]
    normal = tangent[::-1] * [1, -1]
    normal *= np.sign(normal[1])
    left = []
    for n, xy in [(0, (185, 251)), (3, (208, 109)), (4, (253, 165))]:
        c, d = ray(n, xy)
        left.append(
            (c + d * ((point[:2] - c[:2]) @ normal) / (d[:2] @ normal)).tolist()
        )
    # Use the outer observed left edge and the upper roof joint. The sloping
    # lower transition is left with the wider ground-floor envelope.
    return dict(
        left_x=min(p[0] for p in left),
        right_x=float(point[0]),
        above_z=float(point[2]),
        right_junction=point.tolist(),
        left_observations=left,
        normal=normal.tolist(),
        check_frame=6,
        check_px=float(err),
    )

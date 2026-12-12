"""Limit exterior fusion volumes to photographed building silhouettes."""

import cv2 as cv
import numpy as np
from outline import OUTLINES
from wall_controls import raw

# Raw 320x240 reference photos. Include the eaves and entrance steps.
FRONT = {
    0: [
        (114, 0),
        (247, 0),
        (248, 236),
        (112, 239),
        (112, 160),
        (91, 162),
        (68, 111),
        (90, 63),
        (111, 64),
    ],
    4: [
        (0, 66),
        (108, 68),
        (108, 51),
        (157, 27),
        (208, 49),
        (205, 66),
        (319, 65),
        (319, 222),
        (228, 228),
        (204, 239),
        (112, 239),
        (68, 220),
        (0, 217),
    ],
    17: [(0, 0), (274, 0), (278, 239), (0, 239)],
    21: [(0, 0), (312, 0), (314, 239), (0, 239)],
}
SIDE = {
    72: [(24, 0), (292, 0), (292, 125), (257, 152), (117, 155), (0, 134), (0, 121)],
    76: [
        (28, 0),
        (151, 0),
        (221, 34),
        (209, 88),
        (198, 108),
        (219, 204),
        (286, 228),
        (285, 239),
        (0, 239),
        (0, 94),
    ],
    80: [(0, 0), (192, 0), (190, 61), (176, 83), (184, 201), (200, 239), (0, 239)],
}


def masks(label, model):
    if label == "Bay windows":
        shapes = {n: raw(poly, True) / 3 for n, poly in OUTLINES.items()}
    elif label == "Side wall":
        shapes = SIDE
    elif label in ("Entrance", "Front return"):
        shapes = FRONT
    else:
        return []
    ims = {int(im.name[6:11]): im for im in model.images.values()}
    result = []
    for n, poly in shapes.items():
        if n not in ims:
            continue
        im = ims[n]
        mask = np.zeros((240, 320), "u1")
        cv.fillPoly(mask, [np.rint(poly).astype("i4")], 1)
        result.append(
            (
                im,
                model.camera(im.camera_id),
                mask,
                cv.dilate(mask, np.ones((9, 9), "u1")),
            )
        )
    return result


def crop(views, maps, controls):
    if not controls:
        return maps
    result = []
    for v, z in zip(views, maps):
        y, x = np.nonzero(z)
        rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(v.K).T
        xyz = (rays * z[y, x, None]) @ v.R + v.center
        inside = np.zeros(len(y), "u1")
        outside = inside.copy()
        for im, cam, mask, wide in controls:
            q = im.cam_from_world() * xyz
            uv = cam.img_from_cam(q) * 320 / cam.width
            u, b = np.rint(np.nan_to_num(uv, nan=-1000).clip(-1e4, 1e4)).astype("i4").T
            seen = (q[:, 2] > 0) & (u >= 0) & (u < 320) & (b >= 0) & (b < 240)
            u = u.clip(0, 319)
            b = b.clip(0, 239)
            inside += seen & (mask[b, u] > 0)
            outside += seen & (wide[b, u] == 0)
        valid = (inside >= 1) & (outside == 0)
        filtered = np.zeros_like(z)
        filtered[y[valid], x[valid]] = z[y[valid], x[valid]]
        result.append(filtered)
    return result

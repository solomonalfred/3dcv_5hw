"""Resample photographed patches of the street-facing plaster onto measured planes."""

import cv2 as cv
import numpy as np
from build import calibration, image, plan, project, holdouts
from facade import WALLS
from street_windows import measured_windows, masks as street_masks
from wall_controls import raw

# Each polygon follows visible plaster in the upright source image. Holes
# exclude the glazing, vegetation, lights and objects standing in front of it.
PATCHES = {
    "porch": {
        24: (
            [(61, 2), (180, 2), (180, 134), (134, 130), (117, 150), (63, 139)],
            [
                [(80, 0), (110, 0), (110, 83), (78, 84)],
                [(126, 5), (151, 5), (154, 40), (126, 43)],
            ],
        ),
        30: (
            [(64, 0), (182, 0), (182, 139), (151, 174), (68, 153)],
            [[(109, 0), (145, 0), (145, 67), (109, 71)]],
        ),
        275: ([(10, 0), (85, 0), (90, 177), (11, 209)], []),
    },
    "west_front": {
        76: (
            [
                (50, 7),
                (114, 7),
                (168, 34),
                (150, 66),
                (149, 108),
                (158, 137),
                (159, 164),
                (43, 181),
            ],
            [
                [(115, 24), (147, 24), (149, 68), (114, 68)],
                [(116, 95), (150, 95), (150, 150), (116, 151)],
            ],
        ),
        81: (
            [(10, 1), (131, 1), (135, 30), (142, 34), (142, 123), (27, 150)],
            [[(95, 52), (132, 56), (134, 110), (96, 110)]],
        ),
    },
    "east_front": {
        273: (
            [
                (59, 2),
                (71, 5),
                (102, 19),
                (112, 69),
                (90, 95),
                (91, 123),
                (107, 169),
                (107, 176),
                (65, 178),
            ],
            [
                [(73, 24), (103, 26), (106, 69), (72, 65)],
                [(85, 99), (113, 95), (119, 162), (86, 162)],
            ],
        ),
        274: (
            [
                (58, 0),
                (89, 1),
                (105, 15),
                (108, 39),
                (102, 66),
                (90, 85),
                (91, 103),
                (104, 146),
                (110, 155),
                (80, 164),
                (57, 153),
            ],
            [
                [(77, 0), (100, 0), (103, 50), (77, 48)],
                [(78, 96), (114, 95), (114, 153), (78, 153)],
            ],
        ),
        275: (
            [
                (93, 1),
                (120, 1),
                (155, 31),
                (153, 55),
                (137, 69),
                (132, 78),
                (125, 90),
                (137, 122),
                (151, 143),
                (139, 153),
                (106, 154),
                (93, 137),
            ],
            [
                [(103, 0), (145, 0), (145, 53), (103, 51)],
                [(112, 69), (152, 70), (154, 141), (112, 140)],
            ],
        ),
    },
}


def mask_for(n, cam, outer, holes):
    # All panels except 76 are clockwise-upright portrait photographs.
    def convert(points):
        p = np.array(points, dtype=float)
        if n == 76:
            return np.rint(p * 960 / 250).astype("i4")
        return np.rint(np.c_[p[:, 1], 183 - p[:, 0]] * 960 / 244).astype("i4")

    mask = np.zeros((720, 960), "u1")
    cv.fillPoly(mask, [convert(outer)], 1)
    for h in holes:
        cv.fillPoly(mask, [convert(h)], 0)
    return mask


def add_patches(scene, walls):
    rooms = plan()
    held = set(holdouts(rooms).values())
    cams = {
        r["n"]: calibration(r)
        for name in ("Entrance", "Front return", "Side wall")
        for r in rooms[name]
    }
    added = {}
    walls.update(measured_windows(walls["east_front"]))
    patches = PATCHES | street_masks()
    # The uninterrupted yellow strip between the little porch window and the
    # right corner is visible during the return walk as well as on arrival.
    porch_edge = {
        271: [(45, 76), (121, 30), (143, 69), (148, 291), (153, 346), (45, 339)],
        272: [(37, 76), (96, 35), (125, 62), (130, 289), (131, 340), (37, 340)],
        273: [(1, 1), (57, 1), (82, 41), (80, 263), (84, 351), (1, 351)],
        274: [(3, 3), (73, 2), (77, 45), (75, 229), (74, 305), (2, 336)],
        275: [(23, 1), (120, 1), (125, 24), (127, 215), (128, 303), (20, 322)],
    }
    patches["porch"] = dict(patches["porch"])
    patches["porch"].update(
        {
            n: ((np.asarray(poly) * 183 / 270).tolist(), [])
            for n, poly in porch_edge.items()
        }
    )
    for plane, regions in patches.items():
        is_window = plane.endswith("_window")
        wing = "east_front" if is_window else plane
        w = walls[plane]
        normal = np.array(w["normal"])
        tangent = normal[::-1] * [1, -1]
        a, b = {"porch": (-4, 4), "west_front": (-9, -3), "east_front": (3, 10)}[wing]
        # At this spacing the image texture keeps the variations on the wall
        # while the mesh contains a single supported patch per surface cell.
        us = np.arange(a, b, 0.012)
        zs = np.arange(7.5, -0.51, -0.012)
        u, z = np.meshgrid(us, zs)
        xy = u[..., None] * tangent + w["offset"] * normal
        world = np.dstack([xy, z])
        h, width = z.shape

        def mapping(n):
            pix, depth = project(cams[n], world.reshape(-1, 3))
            return (pix - 0.5).reshape(h, width, 2).astype("f4"), depth.reshape(
                h, width
            ) > 0

        region = np.zeros((h, width), bool)
        masks = {n: mask_for(n, cams[n], *poly) for n, poly in regions.items()}
        if plane == "porch":
            refmask = np.zeros((720, 960), "u1")
            for n, p, poly, holes in WALLS[:2]:
                cv.fillPoly(refmask, [np.rint(raw(poly, p)).astype("i4")], 1)
            masks[19] = refmask
        for n, mask in masks.items():
            uv, front = mapping(n)
            region |= (cv.remap(mask, uv, None, cv.INTER_NEAREST) > 0) & front
        if plane == "porch":
            region &= ~((abs(xy[..., 0]) < 0.63) & (z >= 0) & (z <= 2.74))
        which = {
            "porch": [
                15,
                16,
                18,
                21,
                22,
                24,
                25,
                27,
                28,
                30,
                31,
                267,
                268,
                269,
                270,
                271,
                273,
                274,
                275,
                276,
                277,
                278,
                279,
            ],
            "west_front": [73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84],
            "east_front": [270, 271, 272, 273, 274, 275, 276, 277],
        }[wing]
        rgb = {}
        valid = {}
        for n in which:
            if n not in cams or n in held or (is_window and n not in masks):
                continue
            uv, front = mapping(n)
            valid[n] = (
                region
                & front
                & (uv[:, :, 0] > 1)
                & (uv[:, :, 0] < 958)
                & (uv[:, :, 1] > 1)
                & (uv[:, :, 1] < 718)
            )
            if n in masks:
                valid[n] &= cv.remap(masks[n], uv, None, cv.INTER_NEAREST) > 0
            rgb[n] = cv.remap(image(n), uv, None, cv.INTER_LINEAR).astype("i2")
        # Choose the sharpest source supported by two separated neighbours.
        # The masks and the yellow chroma test exclude trees, glass and the open door.
        best = np.zeros((h, width), "u1")
        texture = np.zeros((h, width, 3), "u1")
        for n in rgb:
            color = rgb[n]
            blue, green, red = cv.split(color)
            votes = np.zeros_like(best)
            for m in rgb:
                if n == m or np.linalg.norm(cams[n]["C"] - cams[m]["C"]) < (
                    0.10 if wing == "east_front" else 0.22
                ):
                    continue
                votes += valid[m] & (np.abs(color - rgb[m]).mean(2) < 16)
            material = (
                (green < 1.12 * red + 4)
                if is_window
                else ((red > blue + 27) & (green > blue + 12) & (red >= green - 6))
            )
            use = valid[n] & (votes >= 2) & (votes > best) & material
            best[use] = votes[use]
            texture[use] = color[use]
        good = best > 0
        step = 2 if wing == "east_front" else 4
        cell = cv.erode(good.astype("u1"), np.ones((step + 1, step + 1), "u1"))[
            ::step, ::step
        ].astype(bool)
        yy, xx = np.indices(cell.shape)
        ids = yy * cell.shape[1] + xx
        quads = cell[:-1, :-1] & cell[1:, :-1] & cell[:-1, 1:] & cell[1:, 1:]
        i = ids[:-1, :-1][quads]
        k = cell.shape[1]
        faces = np.concatenate([np.c_[i, i + 1, i + k], np.c_[i + 1, i + k + 1, i + k]])
        if not len(faces):
            continue
        used, inv = np.unique(faces, return_inverse=True)
        uv = np.dstack([(step * xx + 0.5) / width, (step * yy + 0.5) / h]).reshape(
            -1, 2
        )
        ok, png = cv.imencode(".png", texture)
        if not ok:
            raise OSError("PNG encoding failed")
        scene.add(
            "Фасад · " + plane,
            world[::step, ::step].reshape(-1, 3)[used],
            inv.reshape(-1, 3)[:, ::-1],
            uv[used],
            atlas=png.tobytes(),
        )
        added[plane] = dict(
            triangles=len(faces), source_frames=list(rgb), texel_m=0.012
        )
    return added

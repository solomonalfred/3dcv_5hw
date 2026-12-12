"""Estimate visible facade planes using MVS points and verify them in adjacent photos."""

from functools import lru_cache
import cv2 as cv
import numpy as np
from reconstruct import data, frame, number, rt, upper
from surface import patches

# Visible wall boundaries digitized in the indicated photograph. Windows, doors,
# balcony and foliage may have different depths, so exclude them from the plane.
WALLS = [
    (19, True, [(0, 75), (76, 78), (82, 149), (94, 432), (0, 437)], []),
    (
        19,
        True,
        [
            (241, 51),
            (279, 54),
            (281, 119),
            (303, 119),
            (310, 54),
            (410, 52),
            (404, 163),
            (417, 177),
            (419, 211),
            (478, 209),
            (478, 426),
            (409, 443),
            (375, 337),
            (256, 343),
        ],
        [],
    ),
    (
        19,
        True,
        [(5, 440), (93, 429), (254, 411), (373, 416), (478, 460), (478, 525), (2, 555)],
        [],
    ),
    (
        151,
        True,
        [(121, 0), (265, 0), (283, 470), (118, 483)],
        [
            [(164, 33), (229, 47), (232, 225), (163, 220)],
            [(170, 321), (241, 317), (245, 470), (169, 474)],
        ],
    ),
    (151, True, [(122, 487), (279, 471), (280, 526), (121, 558)], []),
    (151, True, [(2, 475), (115, 490), (114, 557), (4, 543)], []),
    (
        151,
        True,
        [
            (1, 558),
            (117, 564),
            (283, 532),
            (414, 546),
            (478, 529),
            (478, 639),
            (1, 639),
        ],
        [],
    ),
    (
        160,
        True,
        [(230, 303), (307, 272), (325, 88), (335, 74), (348, 535), (224, 510)],
        [
            [(245, 298), (277, 282), (276, 359), (244, 365)],
            [(249, 421), (274, 416), (276, 487), (246, 486)],
            [(301, 413), (340, 410), (344, 536), (300, 530)],
        ],
    ),
    (157, True, [(364, 169), (434, 135), (476, 207), (478, 637), (377, 636)], []),
    (499, True, [(1, 84), (243, 85), (239, 263), (1, 260)], []),
    (499, True, [(3, 411), (410, 411), (408, 577), (3, 581)], []),
    (
        499,
        True,
        [
            (50, 272),
            (477, 276),
            (477, 305),
            (378, 315),
            (366, 354),
            (127, 354),
            (123, 308),
            (84, 298),
            (76, 353),
            (0, 353),
            (1, 289),
        ],
        [],
    ),
    (700, True, [(143, 122), (303, 122), (303, 347), (151, 347)], []),
    (
        700,
        True,
        [
            (155, 364),
            (292, 357),
            (311, 390),
            (323, 392),
            (326, 446),
            (352, 487),
            (370, 518),
            (449, 639),
            (150, 639),
        ],
        [],
    ),
    (
        700,
        True,
        [
            (342, 160),
            (362, 111),
            (478, 0),
            (478, 639),
            (394, 512),
            (394, 393),
            (353, 348),
            (339, 346),
        ],
        [],
    ),
    (
        16,
        True,
        [
            (133, 223),
            (178, 224),
            (177, 207),
            (210, 201),
            (231, 198),
            (235, 356),
            (166, 354),
            (130, 326),
            (91, 307),
            (101, 278),
            (128, 272),
        ],
        [],
    ),
    (
        16,
        True,
        [
            (355, 162),
            (378, 160),
            (388, 170),
            (402, 164),
            (410, 126),
            (479, 126),
            (479, 353),
            (361, 353),
        ],
        [],
    ),
    (16, True, [(146, 418), (358, 410), (464, 421), (479, 469), (80, 471)], []),
    (
        495,
        True,
        [(260, 168), (410, 160), (410, 273), (269, 273), (259, 258), (253, 257)],
        [],
    ),
    (495, True, [(276, 358), (478, 368), (478, 483), (268, 464)], []),
    (
        495,
        True,
        [
            (276, 473),
            (478, 490),
            (478, 636),
            (330, 636),
            (276, 563),
            (192, 538),
            (203, 523),
        ],
        [],
    ),
    (
        76,
        False,
        [
            (89, 0),
            (204, 0),
            (319, 56),
            (318, 88),
            (298, 116),
            (321, 128),
            (284, 149),
            (282, 238),
            (310, 274),
            (307, 315),
            (76, 357),
        ],
        [
            [(220, 43), (274, 55), (276, 122), (221, 110)],
            [(228, 185), (281, 192), (284, 280), (229, 284)],
        ],
    ),
    (
        72,
        True,
        [(180, 233), (225, 24), (227, 523), (171, 500)],
        [
            [(194, 337), (212, 322), (211, 455), (194, 459)],
            [(169, 367), (194, 366), (194, 411), (169, 415)],
        ],
    ),
    (
        157,
        True,
        [(180, 101), (241, 49), (240, 637), (118, 637)],
        [
            [(199, 109), (231, 88), (229, 162), (197, 180)],
            [(190, 253), (223, 239), (219, 381), (174, 393)],
            [(159, 489), (209, 479), (202, 639), (150, 639)],
        ],
    ),
    (
        157,
        True,
        [(246, 48), (339, 64), (362, 480), (370, 639), (243, 639)],
        [
            [(278, 78), (321, 84), (325, 153), (277, 146)],
            [(279, 228), (332, 232), (342, 380), (276, 379)],
            [(290, 483), (357, 478), (365, 639), (290, 639)],
        ],
    ),
    (
        159,
        True,
        [
            (98, 521),
            (113, 405),
            (123, 318),
            (178, 293),
            (190, 275),
            (195, 221),
            (178, 220),
            (170, 200),
            (246, 124),
            (234, 420),
            (222, 571),
            (96, 532),
        ],
        [
            [(145, 325), (173, 317), (169, 384), (141, 392)],
            [(130, 450), (157, 448), (153, 522), (124, 521)],
            [(183, 448), (221, 446), (216, 571), (177, 566)],
            [(217, 167), (232, 159), (229, 208), (213, 217)],
        ],
    ),
    (
        154,
        True,
        [(146, 110), (349, 136), (371, 421), (184, 509), (113, 516), (129, 218)],
        [
            [(176, 143), (203, 135), (239, 147), (242, 203), (174, 200)],
            [(171, 263), (242, 267), (240, 351), (167, 349)],
            [(167, 430), (234, 430), (235, 471), (165, 472)],
        ],
    ),
]


def project(i, xyz):
    pc = xyz @ rt[i, :, :3].T + rt[i, :, 3]
    z = pc[:, 2]
    nd = pc[:, :2] / np.maximum(0.001, z[:, None])
    K = data["K"][i] * (960 / data["wh"][i, 0])
    uv = (
        nd * (1 + data["k1"][i] * np.sum(nd**2, axis=1, keepdims=True)) * np.diag(K)[:2]
        + K[:2, 2]
    )
    return uv, z


@lru_cache(40)
def features(i):
    key, desc = cv.SIFT_create(nfeatures=4200).detectAndCompute(frame(i)[1], None)
    uv = np.float32([k.pt for k in key])
    K = data["K"][i].copy()
    K[:2] *= 960 / data["wh"][i, 0]
    nd = cv.undistortPoints(
        uv.reshape(-1, 1, 2), K, np.array([data["k1"][i], 0, 0, 0.0])
    ).reshape(-1, 2)
    root = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-8))
    return uv, nd, root


def measured_features(i, mask, ids):
    uv, nd, desc = features(i)
    inside = mask[uv[:, 1].astype(int), uv[:, 0].astype(int)].astype(bool)
    result = []
    if not inside.any():
        return np.empty((0, 3))
    matcher = cv.BFMatcher()
    for j in ids:
        if np.linalg.norm(data["centers"][i] - data["centers"][j]) < 0.08:
            continue
        _, b, other = features(j)
        pairs = matcher.knnMatch(desc[inside], other, k=2)
        good = [a for a, c in pairs if a.distance < 0.75 * c.distance]
        if len(good) < 5:
            continue
        src = nd[inside][[m.queryIdx for m in good]]
        dst = b[[m.trainIdx for m in good]]
        X = cv.triangulatePoints(rt[i], rt[j], src.T, dst.T).T
        X = X[:, :3] / X[:, 3:]
        keep = np.isfinite(X).all(axis=1)
        for k, rays in [(i, src), (j, dst)]:
            pc = X @ rt[k, :, :3].T + rt[k, :, 3]
            keep &= (pc[:, 2] > 0.1) & (
                np.linalg.norm(pc[:, :2] / pc[:, 2:] - rays, axis=1) < 0.0017
            )
        u, v = X - data["centers"][i], X - data["centers"][j]
        keep &= np.linalg.norm(np.cross(u, v), axis=1) > 0.02 * np.linalg.norm(
            u, axis=1
        ) * np.linalg.norm(v, axis=1)
        result.extend(X[keep])
    return np.array(result).reshape(-1, 3)


def surface_points(group, cloud, colors):
    rng = np.random.default_rng(42)
    # A uniform spatial sample prevents high-detail trim from dominating the fit.
    stride = max(1, len(cloud) // 500000)
    cloud, colors = cloud[::stride], colors[::stride]
    result = []
    for n, portrait, outline, holes in WALLS:
        i = int(np.flatnonzero(number == n)[0])
        if data["component"][i] != group:
            continue

        def raw(poly):
            a = np.array(poly, float)
            return (
                np.column_stack([a[:, 1], 480 - a[:, 0]]) * 1.5 if portrait else a * 2
            )

        mask = np.zeros((720, 960), np.uint8)
        cv.fillPoly(mask, [raw(outline).astype(np.int32)], 1)
        for hole in holes:
            cv.fillPoly(mask, [raw(hole).astype(np.int32)], 0)
        uv, z = project(i, cloud)
        keep = (
            (z > 0.2)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < 960)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < 720)
        )
        pts = cloud[keep]
        pix = uv[keep].astype(int)
        inside = mask[pix[:, 1], pix[:, 0]] > 0
        photo = frame(i)[0][pix[:, 1], pix[:, 0], ::-1]
        color_agrees = np.abs(photo.astype(float) - colors[keep]).mean(axis=1) < 28
        pts, pix = pts[inside & color_agrees], pix[inside & color_agrees]
        ids = np.flatnonzero(
            (data["component"] == group) & (abs(number - n) <= 12) & (number != n)
        )
        anchors = measured_features(i, mask, ids)
        pts = np.concatenate([pts, anchors])
        if len(pts) < 100:
            continue
        take = rng.choice(len(pts), min(4500, len(pts)), replace=False)
        sample = pts[take]
        tol = 0.045 if group == "mesh" else 0.06
        best_count = 0
        for _ in range(350):
            a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
            normal = np.cross(b - a, c - a)
            norm = np.linalg.norm(normal)
            if norm < 1e-5:
                continue
            normal /= norm
            distance = normal @ a
            count = np.sum(abs(sample @ normal - distance) < tol)
            if count > best_count:
                best_count = count
                best = normal, distance
        if best_count < 3:
            continue
        normal, distance = best
        support = pts[abs(pts @ normal - distance) < tol]
        center = support.mean(axis=0)
        normal = np.linalg.svd(support - center, full_matrices=False)[2][-1]
        distance = normal @ center
        # Intersect source rays with the fitted surface at observed image pixels.
        yy, xx = np.indices((720, 960), dtype=np.float32)
        coords = np.stack([xx, yy], axis=-1)
        K = data["K"][i].copy()
        K[:2] *= 960 / data["wh"][i, 0]
        distortion = np.array([data["k1"][i], 0, 0, 0.0])
        nd = cv.undistortPoints(coords.reshape(-1, 1, 2), K, distortion).reshape(-1, 2)
        rays = np.column_stack([nd, np.ones(len(nd))]) @ rt[i, :, :3]
        origin = data["centers"][i]
        den = rays @ normal
        z = np.divide(
            distance - origin @ normal,
            den,
            out=np.zeros_like(den),
            where=abs(den) > 1e-7,
        )
        xyz = (origin + rays * z[:, None]).reshape(720, 960, 3)
        active = mask.astype(bool) & (z.reshape(720, 960) > 0.2)
        yy, xx = np.nonzero(active)
        img = frame(i)[0]
        votes = np.zeros(len(xx), np.uint8)
        ids = np.flatnonzero(
            (data["component"] == group) & (abs(number - n) <= 12) & (number != n)
        )
        for j in ids:
            if np.linalg.norm(data["centers"][i] - data["centers"][j]) < 0.08:
                continue
            uv, zj = project(j, xyz[yy, xx])
            u, v = np.rint(np.clip(uv, -10000, 10000)).astype(np.int64).T
            valid = (zj > 0.2) & (u >= 0) & (v >= 0) & (u < 960) & (v < 720)
            error = abs(
                frame(j)[0][v.clip(0, 719), u.clip(0, 959)].astype(float) - img[yy, xx]
            ).mean(axis=1)
            votes += valid & (error < 24)
        good = np.zeros_like(active)
        good[yy, xx] = votes >= 2
        # Require local MVS support within a few percent of the image width.
        uv, _ = project(i, support)
        support_mask = np.zeros_like(mask)
        uv = uv.astype(int)
        support_mask[uv[:, 1].clip(0, 719), uv[:, 0].clip(0, 959)] = 1
        hull = cv.convexHull(uv.astype(np.int32))
        span = np.zeros_like(mask)
        cv.fillConvexPoly(span, hull, 1)
        good &= span.astype(bool) & (
            cv.distanceTransform(1 - support_mask, cv.DIST_L2, 3) < 100
        )
        if best_count / len(sample) < 0.12 or good.sum() < 1200:
            continue
        patch = patches(xyz, img[:, :, ::-1], good, z.reshape(720, 960))
        if not len(patch[2]):
            continue
        result.append((*patch, n))
        print(
            "Surface",
            n,
            len(support),
            round(good.sum() / mask.sum(), 3),
            len(patch[2]),
            flush=True,
        )
    return result


def plane_patches(group, ply):
    with ply.open("rb") as f:
        while f.readline() != b"end_header\n":
            pass
        cloud = np.fromfile(f, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    xyz = cloud["xyz"]
    if group == "upper_storey_0":
        R, t, scale = upper
        xyz = xyz @ R.T * scale + t
    chunks = surface_points(group, xyz, cloud["rgb"])
    if group == "upper_storey_0":
        chunks = [((p - t) @ R / scale, c, f, n) for p, c, f, n in chunks]
    return chunks

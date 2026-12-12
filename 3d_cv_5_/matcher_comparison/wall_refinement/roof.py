"""Measure the visible street eave in several photographs and the front gable on its surveyed plane."""

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from common import ROOMS, WALLS, calibration, image, project
from optics import photo_surface, rays

# Endpoints along the same unoccluded roof edge in upright, 480px-long photos.
# First pair is the upper lip of the dark gutter, second its lower lip.
LINES = {
    0: (((266, 170), (339, 169)), ((266, 175.5), (339, 175))),
    3: (((285, 95.5), (383, 112)), ((285, 99), (383, 116))),
    4: (((315, 108), (397, 108)), ((315, 114), (397, 113))),
    6: (((270, 21), (326, 30)), ((270, 28), (326, 37))),
    7: (((225, 18.5), (320, 12)), ((225, 26), (320, 19))),
    272: (((166, 5), (253, 34)), ((166, 19), (253, 47))),
    273: (((188, 4.5), (215, 20)), ((188, 17), (215, 33))),
}


def raw(n, q):
    p = np.asarray(q)
    return 2 * p if n in (3, 4) else 2 * np.stack([p[..., 1], 359 - p[..., 0]], axis=-1)


def fit_line(cams, j):
    planes = {}
    for n, lines in LINES.items():
        ref = np.asarray(lines[j])
        delta = ref[1] - ref[0]
        u = np.linspace(0, 1, 45)
        xy = ref[0] + u[:, None] * delta
        bgr = image(n)
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype("f4")
        direction = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        levels = np.arange(-2, 2.1, 0.25)
        uv = raw(n, xy[:, None] + levels[None, :, None] * direction)
        val = cv.remap(gray, uv.astype("f4"), None, cv.INTER_LINEAR)
        gradient = np.gradient(val, axis=1) * (-1 if j == 0 else 1)
        edge = xy + levels[gradient.argmax(1)][:, None] * direction
        p = rays(cams[n], raw(n, edge))
        # Least trimmed squares for occasional leaves crossing the edge.
        for _ in range(3):
            norm = np.linalg.svd(p, full_matrices=False)[2][-1]
            dist = abs(p @ norm)
            p = p[dist <= np.quantile(dist, 0.85)]
        planes[n] = norm
    train = [0, 3, 6, 7, 272, 273]
    normals = np.stack([planes[n] for n in train])
    dir3 = np.linalg.svd(normals, full_matrices=False)[2][-1]
    dir3 *= np.sign(dir3[0])

    def endpoints(v, xs):
        return np.array([[x, v[0] + v[1] * x, v[2] + v[3] * x] for x in xs])

    def residual(v, ids):
        ds = []
        for n in ids:
            cam = cams[n]
            pl = WALLS["east_front"]
            d = rays(cam, raw(n, LINES[n][j]))
            nn = np.r_[pl["normal"], 0.0]
            guess = cam["C"] + d * ((pl["offset"] - cam["C"] @ nn) / (d @ nn))[:, None]
            w = endpoints(v, guess[:, 0])
            r = w - cam["C"]
            z = (r @ cam["B"])[:, 2]
            ds.extend(r @ planes[n] * cam["K"][0, 0] / np.maximum(0.3, z))
        return ds

    v = least_squares(
        lambda v: residual(v, train), [1.2, 0, 6.6, 0], loss="soft_l1", f_scale=1.5
    ).x
    return v, float(np.median(np.abs(residual(v, [4]))))


def roof_parts():
    cams = {
        r["n"]: calibration(r)
        for name in ("Entrance", "Front return")
        for r in ROOMS[name]
    }
    pl = WALLS["upper_gable"]
    normal = np.r_[pl["normal"], 0.0]
    off = np.asarray(pl["right_junction"]) @ normal

    def support(w, tex, kind):
        votes = np.zeros(len(w), "i2")
        for n in (0, 1, 6, 7, 9):
            uv, z = project(cams[n], w)
            x, y = np.rint(uv - 0.5).astype("i4").T
            seen = (z > 0) & (x > 0) & (x < 959) & (y > 0) & (y < 719)
            col = image(n)[y.clip(0, 719), x.clip(0, 959)].astype("i2")
            votes += seen & (
                abs(col - tex.astype("i2")).mean(1) < (25 if kind == "plaster" else 45)
            )
        b, g, r = tex.astype("i2").T
        material = (
            ((r > b + 28) & (g > b + 17) & (abs(r - g) < 45) & (g > 110))
            if kind == "plaster"
            else (np.max(tex, axis=1) < 155)
        )
        return (votes > 0) & material

    plaster = [
        (142, 36),
        (220, 18),
        (286, 64),
        (279, 93),
        (276, 134),
        (243, 149),
        (152, 122),
        (141, 100),
    ]
    exclude = [
        [(211, 29), (225, 31), (222, 51), (210, 49)],
        [(188, 81), (200, 75), (219, 77), (234, 89), (230, 134), (185, 128)],
    ]
    panels = [
        photo_surface(
            "gable_plaster",
            cams[3],
            plaster,
            exclude,
            normal,
            off,
            2,
            lambda w, t: support(w, t, "plaster"),
        )
    ]
    rake = [(141, 32), (220.5, 14), (289, 61.5), (288, 65), (220, 17.5), (141.5, 36)]
    panels.append(
        photo_surface(
            "gable_rake",
            cams[3],
            rake,
            [],
            normal,
            off,
            2,
            lambda w, t: support(w, t, "trim"),
        )
    )
    top, etop = fit_line(cams, 0)
    base, ebase = fit_line(cams, 1)

    def line(v, x):
        return np.column_stack([x, v[0] + v[1] * x, v[2] + v[3] * x])

    xs = np.arange(2.15, 8.35, 0.014)
    u = np.linspace(0, 1, 18)[:, None, None]
    w = line(top, xs)[None] * (1 - u) + line(base, xs)[None] * u
    uv, z = project(cams[3], w.reshape(-1, 3))
    uv = uv.reshape(*w.shape[:2], 2)
    tex = cv.remap(image(3), (uv - 0.5).astype("f4"), None, cv.INTER_LINEAR)
    ok = (uv[:, :, 0] > 565) & (uv[:, :, 0] < 790) & (z.reshape(w.shape[:2]) > 0)
    # Verify the predicted ribbon on two other photos, excluding the held-out view.
    agree = np.zeros_like(ok, "u1")
    for n in (0, 6, 7, 272, 273):
        p, z = project(cams[n], w.reshape(-1, 3))
        p = p.reshape(uv.shape)
        col = cv.remap(image(n), (p - 0.5).astype("f4"), None, cv.INTER_LINEAR)
        agree += (
            (z.reshape(ok.shape) > 0)
            & (p[:, :, 0] > 0)
            & (p[:, :, 0] < 959)
            & (p[:, :, 1] > 0)
            & (p[:, :, 1] < 719)
            & (np.abs(tex.astype("i2") - col).mean(2) < 34)
        )
    ok &= agree >= 2
    if (
        max(etop, ebase) < 5
        and np.percentile(np.linalg.norm(line(top, xs) - line(base, xs), axis=1), 95)
        < 0.65
    ):
        panels.append(dict(name="eave_gutter", w=w, tex=tex, ok=ok, eye=cams[3]["C"]))
    return panels, dict(
        check_frame=4,
        edge_error_px=[etop, ebase],
        line_top=top.tolist(),
        line_bottom=base.tolist(),
        gable_plane_source="surveyed porch roof junction and eave ends",
        gutter_train=[0, 3, 6, 7, 272, 273],
    )

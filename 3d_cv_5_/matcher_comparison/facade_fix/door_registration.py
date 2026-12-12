"""Cross-register the orange room via the doorway photographed from both sides of the hall."""

import json
import os
from pathlib import Path
import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SURVEY = json.loads((HERE.parent / "cameras.json").read_text())
WORK = Path(os.getenv("HOUSE_COLMAP_WORK", "/tmp/full_house_colmap"))
# Upright pixels on 540 x 720 photographs. The four trim corners are ordered
# upper left, upper right, lower left, lower right as seen from the hall.
HALL = {
    304: [(346, 332), (379, 359), None, (400, 666)],
    305: [(249, 232), (286, 273), (248, 622), (285, 560)],
    306: [(118, 131), (173, 188), (118, 552), (168, 486)],
    470: [None, None, None, (463, 465)],
    474: [(403, 156), None, None, None],
    477: [(403, 76), (522, 8), None, None],
}
CROSS = {
    348: [None, (521, 159), None, (516, 472)],
    349: [(269, 149), (440, 140), (270, 458), (429, 465)],
    350: [(98, 128), (291, 131), (119, 490), (294, 479)],
    351: [(75, 130), (292, 139), (87, 544), (290, 533)],
}
# Right end of the curtain rail, top of the slim loudspeaker beside the TV,
# and the centre of the switch on the hall side of the door.
FAR = {
    348: [(460, 230), (473, 316), None],
    349: [(374, 219), (383, 306), (478, 370)],
    350: [(227, 219), (242, 308), (338, 375)],
    351: [(225, 240), (238, 333), (341, 414)],
}
NEAR = {
    363: [(402, 180), (414, 325)],
    379: [(397, 162), (423, 379)],
    380: [(291, 180), (316, 391)],
    382: [(326, 98), (365, 345)],
    385: [(330, 75), (362, 377)],
}


def coordinates(model, room):
    rows = SURVEY[room]
    images = {int(im.name[6:11]): im for im in model.images.values()}
    poses = [images[r["n"]] for r in rows]
    basis = np.stack([r["basis"] for r in rows])
    rot = (
        Rotation.from_matrix(
            basis @ np.stack([im.cam_from_world().rotation.matrix() for im in poses])
        )
        .mean()
        .as_matrix()
    )
    x = np.stack([im.projection_center() for im in poses]) @ rot.T
    y = np.stack([r["center"] for r in rows])
    scale = ((x - x.mean(0)) * (y - y.mean(0))).sum() / np.square(x - x.mean(0)).sum()
    return scale, rot, (y - scale * x).mean(0)


def views(model, tr):
    s, r, t = tr
    return {
        int(i.name[6:11]): (
            s * r @ i.projection_center() + t,
            r @ i.cam_from_world().rotation.matrix().T,
            model.camera(i.camera_id),
        )
        for i in model.images.values()
    }


def project(cam, world):
    c, b, k = cam
    q = (world - c) @ b
    f, cx, cy, rad = k.params
    xy = q[:, :2] / np.where(abs(q[:, 2:]) > 1e-6, q[:, 2:], 1e-6)
    uv = (
        (f * xy * (1 + rad * (xy * xy).sum(1, keepdims=True)) + [cx, cy])
        * 720
        / k.width
    )
    return np.column_stack([540 - uv[:, 1], uv[:, 0]])


def triang(cams, obs, skip=()):
    out = []
    for j in range(len(next(iter(obs.values())))):
        sel = [
            (cams[n], v[j])
            for n, v in obs.items()
            if n not in skip and v[j] is not None
        ]
        planes = []
        centres = []
        for (c, b, k), (x, y) in sel:
            d = b @ np.r_[k.cam_from_img(np.array([y, 540 - x]) * k.width / 720), 1.0]
            d /= np.linalg.norm(d)
            planes.append(np.eye(3) - np.outer(d, d))
            centres.append(c)
        planes = np.array(planes)
        p = np.linalg.solve(planes.sum(0), np.einsum("nij,nj->i", planes, centres))
        fit = least_squares(
            lambda a: np.concatenate(
                [project(cam, a[None])[0] - pix for cam, pix in sel]
            ),
            p,
            loss="soft_l1",
            f_scale=2,
        )
        out.append(fit.x)
    return np.array(out)


def similarity(a, b):
    x = a - a.mean(0)
    y = b - b.mean(0)
    U, D, V = np.linalg.svd(x.T @ y)
    J = np.diag([1.0, 1.0, np.linalg.det(V.T @ U.T)])
    r = V.T @ J @ U.T
    s = (D * J.diagonal()).sum() / (x * x).sum()
    return s, r, b.mean(0) - s * r @ a.mean(0)


def errors(views, observations, points, only):
    return [
        float(np.linalg.norm(project(views[n], points[j : j + 1])[0] - p))
        for n in only
        for j, p in enumerate(observations[n])
        if p is not None
    ]


def register():
    hall, cross, room = [
        pycolmap.Reconstruction(WORK / "sparse" / str(i)) for i in (2, 18, 6)
    ]
    hc = views(hall, coordinates(hall, "Hall"))
    # Both sides of the walking trajectory observe the upper corners. The lower
    # right corner is also visible from the second side once the chair clears it.
    jamb = triang(hc, HALL, skip=(304,))

    def rectangle(v):
        a, b = v[:2], v[2:4]
        return np.array([[*a, v[4]], [*b, v[4]], [*a, v[5]], [*b, v[5]]])

    def hall_residuals(v):
        points = rectangle(v)
        return np.concatenate(
            [
                project(hc[n], points[j : j + 1])[0] - pix
                for n, vals in HALL.items()
                if n != 304
                for j, pix in enumerate(vals)
                if pix is not None
            ]
        )

    jamb = rectangle(
        least_squares(
            hall_residuals,
            np.r_[jamb[0, :2], jamb[1, :2], jamb[0, 2], jamb[2, 2]],
            loss="soft_l1",
            f_scale=2,
        ).x
    )
    xc = views(cross, (1, np.eye(3), np.zeros(3)))
    xj = triang(xc, CROSS, skip=(350,))
    s, r, t = similarity(xj, jamb)

    def tr(p):
        return np.exp(p[6]), Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6]

    def cross_error(p):
        s, r, t = tr(p)
        targets = (jamb - t) @ r / s
        return np.concatenate(
            [
                project(xc[n], targets[j : j + 1])[0] - pix
                for n, vals in CROSS.items()
                if n != 350
                for j, pix in enumerate(vals)
                if pix is not None
            ]
        )

    p = least_squares(
        cross_error,
        np.r_[Rotation.from_matrix(r).as_rotvec(), t, np.log(s)],
        loss="soft_l1",
        f_scale=2,
    ).x
    xc = views(cross, tr(p))
    rc = views(room, coordinates(room, "Living room"))
    obj = triang(rc, NEAR, skip=(380,))
    switch = triang(
        xc, {n: [v[2]] for n, v in FAR.items() if v[2] is not None}, skip=(350,)
    )[0]

    def unpack(v):
        return np.exp(v[6]), Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6]

    def cost(v):
        s, r, t = unpack(v)
        dest = obj @ r.T * s + t
        residuals = []
        for n in (348, 349, 351):
            residuals.extend((project(xc[n], dest) - FAR[n][:2]).ravel())
        residuals.extend(project(rc[361], ((switch - t) @ r / s)[None])[0] - [338, 544])
        for n, line in [(361, [(154, 80), (169, 648)]), (362, [(335, 80), (322, 648)])]:
            # Distance between the two clicked edge samples and the projected
            # infinite jamb line. Use its closest measured corners on the hall side.
            uv = project(rc[n], (jamb[[1, 3]] - t) @ r / s)
            coeff = np.cross(np.r_[uv[0], 1], np.r_[uv[1], 1])
            coeff /= np.linalg.norm(coeff[:2])
            residuals.extend(np.c_[line, [1, 1]] @ coeff)
        residuals.extend((r @ up - [0, 0, 1.0]) * 45)
        residuals.append(((s * r @ floor + t)[2] - jamb[2, 2]) * 70)
        return residuals

    from patch_planes import plane_patch

    floor, up, support = plane_patch(
        room,
        "Living room",
        {
            363: (85, 203, 138, 284),
            364: (106, 213, 201, 286),
            365: (105, 224, 205, 285),
            379: (125, 249, 193, 294),
            380: (123, 244, 205, 290),
            382: (119, 250, 176, 292),
        },
        axis=np.array([0, 0, 1]),
    )
    up *= np.sign(up[2])
    far = triang(xc, FAR, skip=(350,))
    fits = []
    for yaw in np.radians([130, -130, 150, -150, 180, 90, -90]):
        r0 = Rotation.from_euler("z", yaw).as_matrix()
        for scale in (0.6, 1.0, 1.4):
            t0 = far[0] - scale * r0 @ obj[0]
            start = np.r_[Rotation.from_matrix(r0).as_rotvec(), t0, np.log(scale)]
            fit = least_squares(cost, start, loss="soft_l1", f_scale=2, max_nfev=300)
            s, r, t = unpack(fit.x)
            if (
                0.3 < s < 2.5
                and r[2, 2] > 0.85
                and ((switch - t) @ r / s - rc[361][0]) @ rc[361][1][:, 2] > 0
                and ((obj @ r.T * s + t) - xc[350][0]).dot(xc[350][1][:, 2]).min() > 0
            ):
                fits.append(fit)
    fit = min(fits, key=lambda f: f.cost)
    s, r, t = unpack(fit.x)
    dest = obj @ r.T * s + t
    centre, basis, camera = xc[350]
    frame350 = dict(
        n=350,
        center=centre.tolist(),
        basis=basis.tolist(),
        mirror=[],
        params=(
            camera.params
            * np.array([960 / camera.width, 960 / camera.width, 720 / camera.height, 1])
        ).tolist(),
    )
    old_depth = (obj - centre) @ basis[:, 2]
    old_error = np.linalg.norm(project(xc[350], obj) - FAR[350][:2], axis=1)
    return dict(
        hall_view=frame350,
        scale=s,
        rotation=r.tolist(),
        translation=t.tolist(),
        yaw_deg=float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))),
        floor_support=int(support),
        floor_height=float((s * r @ floor + t)[2]),
        jamb=jamb.tolist(),
        hall_check_px=errors(hc, HALL, jamb, [304]),
        cross_check_px=errors(xc, CROSS, jamb, [350]),
        local_check_px=errors(rc, NEAR, obj, [380]),
        through_door_check_px=np.linalg.norm(
            project(xc[350], dest) - FAR[350][:2], axis=1
        ).tolist(),
        through_door_before_depth=old_depth.tolist(),
        through_door_before_px=[
            float(err) if depth > 0 else None
            for err, depth in zip(old_error, old_depth)
        ],
        fit_residuals_px=np.array(cost(fit.x)).round(2).tolist(),
    )


if __name__ == "__main__":
    print(json.dumps(register(), indent=2))

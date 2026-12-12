"""Constrain the courtyard local SfM with shared windows measured on both storeys."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from wall_controls import WING, BAY, LEFT_BAY, raw
from registration import BAY_INSIDE, SILL_OUT, SILL_IN, projection
from room_alignment import green
from level import rotation_to_up
from outline import OUTLINES
import cv2 as cv


def raw_rays(model, im, pixels):
    cam = model.camera(im.camera_id)
    line = cam.cam_from_img(pixels * cam.width / 960)
    return (
        np.column_stack([line, np.ones(len(line))])
        @ im.cam_from_world().rotation.matrix()
    )


def candidates():
    from surfaces import work, pc

    for p in (work / "sparse").glob("*/images.bin"):
        m = pc.Reconstruction(p.parent)
        ns = {int(im.name[6:11]) for im in m.images.values()}
        if all(n in ns for n in (151, 152, 154, 155, 157, 158, 159, 160)):
            yield p.parent, m


def rays_intersection(cs, ds):
    d = np.array(ds)
    d /= np.linalg.norm(d, axis=2)[:, :, None]
    proj = np.eye(3) - d[:, :, :, None] * d[:, :, None, :]
    return np.linalg.solve(proj.sum(0), np.einsum("nkij,nj->ki", proj, cs)[:, :, None])[
        :, :, 0
    ]


def align(model, global_model):
    from datum import fit

    ims = {int(im.name[6:11]): im for im in model.images.values()}
    all_ims = {int(im.name[6:11]): im for im in global_model.images.values()}
    normals = []
    top = []
    for panel in [WING, BAY, LEFT_BAY]:
        for n, (portrait, pts) in panel.items():
            ds = raw_rays(model, ims[n], raw(pts, portrait))
            for i, j in [(0, 2), (1, 3)]:
                cross = np.cross(ds[i], ds[j])
                normals.append(cross / np.linalg.norm(cross))
                top.append(ds[i] - ds[j])
    up = np.linalg.svd(normals)[2][-1]
    up *= np.sign(np.median(np.array(top) @ up))
    leveling = rotation_to_up(up, np.array([0.0, 0.0, 1.0]))

    def surface_points(panel, picks):
        lines = []
        centers = []
        rays = []
        for n, (p, pts) in panel.items():
            im = ims[n]
            ds = raw_rays(model, im, raw(pts, p))
            for i, j in [(0, 1), (2, 3)]:
                v = np.cross(ds[i], ds[j])
                lines.append(v / np.linalg.norm(v))
            rays.append(ds)
            centers.append(im.projection_center())
        basis = np.linalg.svd(up[None])[2][1:].T
        axis = basis @ np.linalg.svd(np.array(lines) @ basis)[2][-1]
        normal = np.cross(axis, up)
        key = rays_intersection(centers, rays)
        dist = np.median(key @ normal)
        points = []
        for n, pts in picks.items():
            im = ims[n]
            ds = raw_rays(model, im, raw(pts, True))
            c = im.projection_center()
            points.append(c + ds * ((dist - c @ normal) / (ds @ normal))[:, None])
        return np.median(points, axis=0)[::-1]

    local_bay = surface_points(
        LEFT_BAY, {n: pts[:2] for n, (_, pts) in LEFT_BAY.items()}
    )
    local_sill = surface_points(WING, SILL_OUT)
    R0, t0, s0, _ = fit(global_model)
    cs = []
    ds = []
    for n, pts in BAY_INSIDE.items():
        if n == 307:
            continue
        im = all_ims[n]
        uv = np.column_stack([np.array(pts)[:, 1], 720 - np.array(pts)[:, 0]])
        ds.append(raw_rays(global_model, im, uv) @ R0.T)
        cs.append(s0 * R0 @ im.projection_center() + t0)
    target = rays_intersection(cs, ds)
    from reconstruct import survey, rt, data
    from wall_controls import rays

    gr, gt, gs = green
    n = 832
    i = survey.index[n]
    c = (data["centers"][i] - gt) @ gr / gs
    line = rays(n, SILL_IN[n], False) @ rt[i, :, :3] @ gr
    sill = c + line * ((4.18 - c[2]) / line[:, 2])[:, None]
    a = (local_sill.mean(0) - local_bay.mean(0)) @ leveling.T
    b = sill.mean(0) - target.mean(0)
    angle = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])

    def similarity(p):
        R = Rotation.from_euler("z", p[0]).as_matrix() @ leveling
        scale = np.exp(p[1])
        offset = target.mean(0) + p[2:] - scale * R @ local_bay.mean(0)
        return R, offset, scale

    def loss(p):
        r, t, s = similarity(p)
        bay = s * local_bay @ r.T + t
        wing = s * local_sill @ r.T + t
        px, z = projection(832, wing @ gr.T * gs + gt)
        delta = px - raw(SILL_IN[832], False)
        reprojections = []
        for n, pts in BAY_INSIDE.items():
            if n == 307:
                continue
            im = all_ims[n]
            cam = global_model.camera(im.camera_id)
            observed = np.column_stack([np.array(pts)[:, 1], 720 - np.array(pts)[:, 0]])
            predicted = (
                cam.img_from_cam(im.cam_from_world() * ((bay - t0) @ R0 / s0))
                * 960
                / cam.width
            )
            reprojections.extend(((predicted - observed) / 3.0).ravel())
        return np.r_[
            reprojections,
            ((bay - target) / 0.3).ravel(),
            (wing.mean(0) - sill.mean(0)) / 0.6,
            delta.mean(0) / 3.0,
            (delta - delta.mean(0)).ravel() / 90.0,
            (wing[:, 2].mean() - 4.18) / 0.12,
            p[2:] / 0.55,
            np.minimum(z, 0) * 100,
        ]

    p = least_squares(
        loss,
        np.r_[angle, np.log(np.linalg.norm(b) / np.linalg.norm(a)), 0.0, 0.0, 0.0],
        loss="soft_l1",
        f_scale=4,
    ).x
    r, t, s = similarity(p)
    bay = s * local_bay @ r.T + t
    wing = s * local_sill @ r.T + t
    im = all_ims[307]
    cam = global_model.camera(im.camera_id)
    pred = (
        cam.img_from_cam(im.cam_from_world() * ((bay - t0) @ R0 / s0)) * 960 / cam.width
    )
    pts = np.array(BAY_INSIDE[307])
    err = np.linalg.norm(pred - np.column_stack([pts[:, 1], 720 - pts[:, 0]]), axis=1)
    xy, _ = projection(833, wing @ gr.T * gs + gt)
    print(
        "WINDOW CHECK",
        err,
        "upstairs partial sill",
        np.linalg.norm(xy - raw(SILL_IN[833], False), axis=1),
        "center",
        np.linalg.norm((xy - raw(SILL_IN[833], False)).mean(0)),
        flush=True,
    )
    return r, t, s, err


def carve(vertices, faces, model):
    ims = {int(im.name[6:11]): im for im in model.images.values()}
    inside = np.zeros(len(vertices), "u1")
    outside = inside.copy()
    for n, outline in OUTLINES.items():
        if n not in ims:
            continue
        im = ims[n]
        cam = model.camera(im.camera_id)
        q = im.cam_from_world() * vertices
        uv = cam.img_from_cam(q) * 960 / cam.width
        x, y = np.rint(np.nan_to_num(uv, nan=-1e4).clip(-1e4, 1e4)).astype(int).T
        seen = (q[:, 2] > 0) & (x >= 0) & (x < 960) & (y >= 0) & (y < 720)
        mask = np.zeros((720, 960), "u1")
        cv.fillPoly(mask, [raw(outline, True).astype("i4")], 1)
        x = x.clip(0, 959)
        y = y.clip(0, 719)
        inside += seen & (mask[y, x] > 0)
        outside += seen & (cv.dilate(mask, np.ones((13, 13), "u1"))[y, x] == 0)
    return ((inside >= 2) & (outside == 0))[faces].all(axis=1)

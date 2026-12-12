"""One metric frame for the exterior walk from four photographed door jambs."""

from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from exterior_survey import ENTRANCE, CHECK


def observed(cam, points):
    upright = np.asarray(points)
    return (
        np.column_stack([upright[:, 1], 720 * cam.height / cam.width - upright[:, 0]])
        * cam.width
        / 720
    )


def fit(model):
    images = {int(im.name[6:11]): im for im in model.images.values()}
    measured = np.array([[-0.63, 0, 0], [0.63, 0, 0], [-0.63, 0, 2.1], [0.63, 0, 2.1]])
    eyes = []
    directions = []
    for n, pts in ENTRANCE.items():
        im = images[n]
        cam = model.camera(im.camera_id)
        ray = cam.cam_from_img(observed(cam, pts))
        ray = (
            np.column_stack([ray, np.ones(len(ray))])
            @ im.cam_from_world().rotation.matrix()
        )
        directions.append(ray / np.linalg.norm(ray, axis=1)[:, None])
        eyes.append(im.projection_center())
    dirs = np.array(directions)
    lhs = np.eye(3) - dirs[:, :, :, None] * dirs[:, :, None, :]
    corners = np.linalg.solve(
        lhs.sum(0), np.einsum("nkij,nj->ki", lhs, eyes)[:, :, None]
    )[:, :, 0]
    A = corners - corners.mean(0)
    B = measured - measured.mean(0)
    u, d, vt = np.linalg.svd(B.T @ A)
    sign = np.diag([1, 1, np.linalg.det(u @ vt)])
    R = u @ sign @ vt
    s = np.sum(d * np.diag(sign)) / np.sum(A * A)
    t = measured.mean(0) - s * R @ corners.mean(0)

    def residual(params, obs):
        R = Rotation.from_rotvec(params[:3]).as_matrix()
        t = params[3:6]
        s = np.exp(params[6])
        points = (measured - t) @ R / s
        errors = []
        for n, picks in obs.items():
            im = images[n]
            cam = model.camera(im.camera_id)
            uv = cam.img_from_cam(im.cam_from_world() * points)
            errors.extend((uv - observed(cam, picks)) * 720 / cam.width)
        return np.array(errors)

    initial = np.r_[Rotation.from_matrix(R).as_rotvec(), t, np.log(s)]
    params = least_squares(
        lambda p: residual(p, ENTRANCE).ravel(), initial, loss="soft_l1", f_scale=2
    ).x
    err = np.linalg.norm(residual(params, CHECK), axis=1)
    return (
        Rotation.from_rotvec(params[:3]).as_matrix(),
        params[3:6],
        np.exp(params[6]),
        err,
    )

"""Triangulate corresponding architectural corners in calibrated COLMAP views.

Image picks use upright display coordinates on a 960-pixel long side.
The extra clockwise rotation applies only to portrait views.
"""

from pathlib import Path
import numpy as np
from scipy.optimize import least_squares


class Survey:
    def __init__(self, cameras):
        self.data = np.load(cameras)
        self.index = {
            int(Path(s).stem.split("_")[-1]): i
            for i, s in enumerate(self.data["names"])
        }

    def camera(self, n):
        i = self.index[n]
        return (self.data[k][i] for k in ("Rt", "K", "k1", "wh"))

    def ray(self, n, x, y, portrait):
        rt, K, k, wh = self.camera(n)
        w, h = wh
        if portrait:
            x, y = y, 960 * h / w - x
        px = np.array([x, y]) * w / 960
        dist = (px - K[:2, 2]) / np.diag(K)[:2]
        nd = dist.copy()
        for _ in range(6):
            nd = dist / (1 + k * np.dot(nd, nd))
        ray = rt[:, :3].T @ np.r_[nd, 1.0]
        return -rt[:, :3].T @ rt[:, 3], ray / np.linalg.norm(ray)

    def point(self, picks):
        observations = [
            self.ray(n, x, y, portrait)
            for n, x, y, portrait in picks
            if n in self.index
        ]
        if len(observations) < 2:
            raise ValueError(
                "At least two registered views of this landmark are required."
            )
        centers, dirs = map(np.stack, zip(*observations))
        ortho = np.eye(3) - dirs[:, :, None] * dirs[:, None, :]
        init = np.linalg.solve(
            ortho.sum(axis=0), np.einsum("nij,nj->i", ortho, centers)
        )

        def angles(p):
            v = p - centers
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            return (v - dirs).ravel()

        result = least_squares(angles, init, loss="soft_l1", f_scale=0.0016)
        return result.x

    def frame(self, quads, world_bl, horizontal, height):
        # Order of the picks: bottom-left, bottom-right, top-left, top-right.
        pts = np.array(
            [
                self.point(
                    [(n, *corners[j], portrait) for n, portrait, corners in quads]
                )
                for j in range(4)
            ]
        )
        a, b, c, d = pts
        z = (c + d - a - b) * 0.5
        scale = height / np.linalg.norm(z)
        z /= np.linalg.norm(z)
        u = b + d - a - c
        u -= z * (z @ u)
        u /= np.linalg.norm(u)
        v = np.cross(z, u)
        U = np.array([*horizontal, 0.0], float)
        Z = np.array([0.0, 0.0, 1.0])
        rotation = np.column_stack([U, np.cross(Z, U), Z]) @ np.stack([u, v, z])
        shift = np.array(world_bl) - scale * rotation @ a
        return scale, rotation, shift

    def project(self, n, xyz):
        rt, K, k, wh = self.camera(n)
        pc = np.atleast_2d(xyz) @ rt[:, :3].T + rt[:, 3]
        nd = pc[:, :2] / pc[:, 2:]
        px = (
            nd * (1 + k * np.sum(nd * nd, axis=1, keepdims=True)) * np.diag(K)[:2]
            + K[:2, 2]
        )
        return px, pc[:, 2]

"""Measure the actual exported elevation and inspect rays through the former duplicate sash."""

import json
import numpy as np
from common import DEST, WALLS, ZUP, unpack, read
from side_checks import source
from sweep import METHODS


def inspect(stem):
    path = DEST / (stem + ".glb")
    d, _ = read(path)
    del _
    geom = unpack(path)
    labels = [
        d["materials"][p["material"]]["name"] for p in d["meshes"][0]["primitives"]
    ]
    i = labels.index("Walkway / measured stucco")
    p = geom[i]
    w = p[0] @ ZUP
    f = np.vstack(p[-2:])
    v = w[f]
    area = (
        np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum(
            dtype="f8"
        )
        / 2
    )
    normal = np.linalg.svd(w - w.mean(0), full_matrices=False)[2][-1]
    normal *= np.sign(normal[0])
    angle = np.rad2deg(np.arccos(normal[:2] @ WALLS["west_front"]["normal"]))
    stats = dict(
        area_m2=float(area),
        vertices=len(w),
        triangles=len(f),
        vertical_deviation_deg=float(np.rad2deg(abs(np.arcsin(normal[2])))),
        front_corner_angle_deg=float(angle),
        extent=[w.min(0).tolist(), w.max(0).tolist()],
        rays={},
    )
    pos = source(91)[0]
    c, b, k = pos[:3]
    for pixel in ((95, 239), (110, 287), (90, 69)):
        ray = b @ np.linalg.solve(k, np.r_[pixel, 1])
        hits = []
        for name, g in zip(labels, geom):
            q = g[0][np.vstack(g[-2:])]
            e1 = q[:, 1] - q[:, 0]
            e2 = q[:, 2] - q[:, 0]
            a = np.cross(ray, e2)
            det = (e1 * a).sum(1)
            inv = 1 / np.where(abs(det) > 1e-8, det, np.nan)
            s = c - q[:, 0]
            u = (s * a).sum(1) * inv
            qq = np.cross(s, e1)
            vv = (qq @ ray) * inv
            t = (e2 * qq).sum(1) * inv
            good = (u >= 0) & (vv >= 0) & (u + vv <= 1) & (t > 0)
            if good.any():
                hits.append((t[good].min(), name))
        if hits:
            z, name = min(hits)
            stats["rays"][str(pixel)] = dict(
                material=name, world=((c + z * ray) @ ZUP).tolist()
            )
        else:
            stats["rays"][str(pixel)] = None
    return stats


if __name__ == "__main__":
    a = "house_FlexGlue_SGBM_walkway"
    b = "house_FlexGlue_COLMAP_walkway_v3"
    (DEST / "exported_walkway.json").write_text(
        json.dumps({stem: inspect(stem) for stem in [a, b]}, indent=2)
    )

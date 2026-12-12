"""Reconcile overlapping observed wall patches and the visible courtyard eave."""

from functools import lru_cache
import cv2 as cv
import numpy as np
from wall_controls import PANELS, WING, fit_plane, raw, rays
from reconstruct import data, rt, survey
from registration import base_from_source, world_from_source, projection


@lru_cache(2)
def controls(rear):
    result = []
    for ref, obs, n, portrait, outline, holes in PANELS:
        if (ref != 76) != rear:
            continue
        normal, dist, _ = fit_plane(ref, obs)
        mask = np.zeros((720, 960), np.uint8)
        cv.fillPoly(mask, [raw(outline, portrait).astype("int32")], 1)
        for hole in holes:
            cv.fillPoly(mask, [raw(hole, portrait).astype("int32")], 0)
        result.append((n, normal, dist, mask))
    return result


@lru_cache(1)
def eave_height():
    R, t, s = base_from_source(154)
    normal, dist, _ = fit_plane(154, WING)
    heights = []
    for n, picks in {
        152: [(225, 74), (435, 71)],
        154: [(150, 109), (345, 132)],
        155: [(236, 111), (440, 102)],
    }.items():
        i = survey.index[n]
        c = data["centers"][i]
        rays3 = rays(n, picks, True) @ rt[i, :, :3]
        pts = c + rays3 * ((dist - c @ normal) / (rays3 @ normal))[:, None]
        heights.extend((s * pts @ R.T + t)[:, 2])
    return np.median(heights)


def constrain(world, n, model):
    rear = model == "facade_local"
    R, t, s = base_from_source(154 if rear else 76)
    xyz = (world - t) @ R / s
    camera, offset, scale = world_from_source(n)
    center = scale * camera @ data["centers"][survey.index[n]] + offset
    origin = (center - t) @ R / s
    direction = xyz - origin
    # Compare distances in metres; retain window recesses and projecting trim.
    best = np.full(len(xyz), np.inf)
    out = world.copy()
    for ref, normal, dist, mask in controls(rear):
        uv, z = projection(ref, xyz)
        u, v = np.rint(np.clip(uv, -1e5, 1e5)).astype(int).T
        visible = (z > 0) & (u >= 0) & (v >= 0) & (u < 960) & (v < 720)
        wall = visible & mask[v.clip(0, 719), u.clip(0, 959)].astype(bool)
        den = direction @ normal
        factor = np.divide(
            dist - origin @ normal, den, out=np.zeros(len(xyz)), where=abs(den) > 1e-8
        )
        shift = (factor - 1)[:, None] * direction
        length = s * np.linalg.norm(shift, axis=1)
        candidate = world + s * shift @ R.T
        if rear and ref == 154:
            # At the roof-wall junction keep the observed soffit horizontal.
            near = wall & (abs(candidate[:, 2] - eave_height()) < 0.06)
            candidate[near, 2] = eave_height()
        use = wall & (length < 0.14) & (length < best)
        out[use] = candidate[use]
        best[use] = length[use]
    return out


@lru_cache(1)
def surveyed_outline():
    from scipy.spatial import ConvexHull

    R, t, s = base_from_source(154)
    footprints = []
    for ref, obs, n, p, outline, _ in PANELS:
        if ref == 76:
            continue
        normal, dist, _ = fit_plane(ref, obs)
        i = survey.index[n]
        origin = data["centers"][i]
        direction = rays(n, outline, p) @ rt[i, :, :3]
        depth = (dist - origin @ normal) / (direction @ normal)
        footprints.extend((s * (origin + direction * depth[:, None]) @ R.T + t)[:, :2])
    return ConvexHull(footprints).equations


def supported_facade(world, faces):
    # Only the courtyard survey is bounded. Leave a margin for visible eaves
    # and balcony projections outside the wall footprint.
    edges = surveyed_outline()
    valid = np.max(world[:, :2] @ edges[:, :2].T + edges[:, 2], axis=1) <= 1.25
    faces = faces[valid[faces].all(axis=1)]
    ids, indices = np.unique(faces, return_inverse=True)
    return world[ids], indices.reshape(-1, 3)


def photographed_eave():
    """Visible fascia strip below the roof of the courtyard wing."""
    R, t, s = base_from_source(154)
    normal, dist, _ = fit_plane(154, WING)
    heights = []
    for n, picks in {
        152: [(225, 62), (435, 58)],
        154: [(150, 97), (345, 121)],
        155: [(236, 99), (440, 87)],
    }.items():
        i = survey.index[n]
        origin = data["centers"][i]
        direction = rays(n, picks, True) @ rt[i, :, :3]
        pts = (
            origin
            + direction * ((dist - origin @ normal) / (direction @ normal))[:, None]
        )
        heights.extend((s * pts @ R.T + t)[:, 2])
    n = 154
    i = survey.index[n]
    origin = data["centers"][i]
    picks = [(150, 109), (345, 132)]
    direction = rays(n, picks, True) @ rt[i, :, :3]
    local = (
        origin + direction * ((dist - origin @ normal) / (direction @ normal))[:, None]
    )
    line = np.linspace(*(s * local @ R.T + t), 48)
    lower = line.copy()
    lower[:, 2] = eave_height()
    top = line.copy()
    top[:, 2] = np.median(heights)
    xyz = np.vstack([top, lower])
    k = np.arange(47)
    faces = np.vstack(
        [np.column_stack([k, k + 48, k + 1]), np.column_stack([k + 1, k + 48, k + 49])]
    )
    center = R @ origin * s + t
    tri = xyz[faces[0]]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ (center - tri[0]) < 0:
        faces = faces[:, ::-1]
    return xyz, None, faces, n

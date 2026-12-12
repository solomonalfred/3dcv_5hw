"""Small photo-supported triangles from independently registered COLMAP tracks."""

from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
from reconstruct import HERE, data, rt, survey
from registration import world_from_source


def fit_similarity(views):
    # Shared camera axes fix the orientation even along a straight camera path.
    local, world, orient = [], [], []
    for n, image in views:
        r, t, s = world_from_source(n)
        i = survey.index[n]
        pose = image.cam_from_world()
        local.append(image.projection_center())
        world.append(s * r @ data["centers"][i] + t)
        orient.append(r @ rt[i, :, :3].T @ pose.rotation.matrix())
    r = Rotation.from_matrix(orient).mean().as_matrix()
    local, world = np.array(local), np.array(world)
    dist = pdist(local)
    mask = dist > np.median(dist) * 0.25
    scale = np.median(pdist(world)[mask] / dist[mask])
    t = np.median(world - scale * local @ r.T, axis=0)
    return r, t, scale


def build(work, output):
    import pycolmap as pc
    from exterior_constraints import supported_facade

    candidates = {}
    for folder in sorted(work.rglob("images.bin")):
        if "bathroom" in folder.parts and "exhaustive" not in folder.parts:
            continue
        model = pc.Reconstruction(folder.parent)
        views = sorted(
            (int(im.name[6:11]), im)
            for im in model.images.values()
            if int(im.name[6:11]) in survey.index
        )
        for low, high in [(69, 88), (115, 150), (151, 165), (926, 929), (953, 962)]:
            selected = [v for v in views if low <= v[0] <= high]
            if len(selected) < 4:
                continue
            val = selected[1::3]
            train = [v for v in selected if v[0] not in {n for n, _ in val}]
            if len(train) < 3:
                continue
            R, t, s = fit_similarity(train)
            errors = []
            angles = []
            for n, im in val:
                i = survey.index[n]
                r, o, k = world_from_source(n)
                errors.append(
                    np.linalg.norm(
                        s * R @ im.projection_center()
                        + t
                        - (k * r @ data["centers"][i] + o)
                    )
                )
                angles.append(
                    Rotation.from_matrix(
                        R @ im.cam_from_world().rotation.matrix().T @ rt[i, :, :3] @ r.T
                    ).magnitude()
                    * 180
                    / np.pi
                )
            print(
                folder.parent,
                low,
                "held-out camera median, m / degrees",
                np.round([np.median(errors), np.median(angles)], 3),
                flush=True,
            )
            if np.median(errors) > 0.20 or np.median(angles) > 4:
                continue
            for n, im in selected:
                points = [
                    p
                    for p in im.points2D
                    if p.has_point3D()
                    and model.point3D(p.point3D_id).track.length() >= 3
                    and model.point3D(p.point3D_id).error < 1.6
                ]
                if len(points) < 6:
                    continue
                px = np.array([p.xy for p in points])
                local = np.array([model.point3D(p.point3D_id).xyz for p in points])
                z = np.asarray(im.cam_from_world() * local)[:, 2]
                xyz = s * local @ R.T + t
                faces = Delaunay(px).simplices[:, ::-1]
                # Require a second camera to observe every vertex of a face.
                tracks = [
                    {el.image_id for el in model.point3D(p.point3D_id).track.elements}
                    for p in points
                ]
                covisible = np.array(
                    [len(tracks[a] & tracks[b] & tracks[c]) >= 2 for a, b, c in faces]
                )
                spread = np.max(
                    np.linalg.norm(xyz[faces] - xyz[np.roll(faces, 1, axis=1)], axis=2),
                    axis=1,
                )
                screen = np.max(
                    np.linalg.norm(px[faces] - px[np.roll(faces, 1, axis=1)], axis=2),
                    axis=1,
                )
                good = (
                    covisible
                    & (spread < 0.35)
                    & (screen < 125)
                    & (z[faces].min(1) > 0)
                    & (np.ptp(z[faces], axis=1) < 0.09 * z[faces].mean(1))
                )
                if 115 <= n <= 165:
                    from exterior_constraints import surveyed_outline

                    q = surveyed_outline()
                    good &= (np.max(xyz[:, :2] @ q[:, :2].T + q[:, 2], axis=1) <= 1.25)[
                        faces
                    ].all(axis=1)
                faces = faces[good]
                if not len(faces):
                    continue
                ids, idx = np.unique(faces, return_inverse=True)
                if n not in candidates or len(faces) > len(candidates[n][2]):
                    candidates[n] = (
                        xyz[ids].astype("f4"),
                        px[ids].astype("f4"),
                        idx.reshape(-1, 3).astype("u4"),
                    )
    if not candidates:
        raise ValueError("No verified exterior or bathroom components")
    np.savez_compressed(
        output,
        **{
            f"{n}_{key}": arr
            for n, parts in candidates.items()
            for key, arr in zip(("xyz", "pixels", "faces"), parts)
        },
    )
    print(
        "Independent photo patches",
        len(candidates),
        sum(len(f) for _, _, f in candidates.values()),
    )


def read(path):
    with np.load(path) as arrays:
        frames = sorted(int(k.split("_")[0]) for k in arrays if k.endswith("_xyz"))
        return [
            (arrays[f"{n}_xyz"], arrays[f"{n}_pixels"], arrays[f"{n}_faces"], n)
            for n in frames
        ]


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]), HERE / "colmap_observations.npz")

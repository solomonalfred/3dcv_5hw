"""Fuse fresh COLMAP camera blocks. Previous door surveys supply only the site datum."""

from pathlib import Path
import os, json, sys
from functools import lru_cache
import cv2 as cv
import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist

here = Path(__file__).resolve().parent
project = here.parent
work = Path(os.environ.get("HOUSE_COLMAP_WORK", "/tmp/full_house_colmap"))
photos = project.parent / "3d_cv_5/photos"
sys.path.insert(0, str(project))
from registration import base_from_source
from reconstruct import survey, rt, data, masks

sys.path.insert(0, str(project / "3DCV_House/source/photogrammetry"))
from stereo import calibrated_views, estimate_depth
from fusion import fuse
from texturing import texture_mesh
from export import write_glb

# Partition the walk at entrances to keep TSDF resolution uniform across rooms.
blocks = {
    "Entrance": (0, 37),
    "Front return": (265, 279),
    "Side wall": (65, 92),
    "Bay windows": (145, 165),
    "Hall": (280, 325),
    "Sitting room": (327, 360),
    "Living room": (368, 418),
    "Kitchen": (475, 531),
    "Dining area": (540, 600),
    "Lower stairs": (640, 674),
    "Upper stairs": (675, 698),
    "Landing": (694, 711),
    "Study": (715, 777),
    "Green bedroom": (806, 848),
    "Peach bedroom": (853, 886),
    "Bathroom entrance": (925, 929),
    "Bathroom": (953, 962),
    "Bathroom window": (931, 946),
}


@lru_cache(1024)
def anchor(n):
    if n not in survey.index:
        return None
    i = survey.index[n]
    if data["component"][i] not in ("mesh", "facades_1", "upper_storey_0"):
        return None
    r, t, s = base_from_source(n)
    return r @ data["centers"][i] * s + t, r @ rt[i, :, :3].T


def residual(R, t, s, x, y, axes):
    distance = np.linalg.norm(s * x @ R.T + t - y, axis=1)
    angle = Rotation.from_matrix(axes @ R.T).magnitude() * 180 / np.pi
    return distance, angle


def place(model, ns):
    ims = {int(im.name[6:11]): im for im in model.images.values()}
    ns = sorted(set(ns) & ims.keys())
    ns = [n for n in ns if anchor(n) is not None]
    if len(ns) < 5:
        return None
    x = np.array([ims[n].projection_center() for n in ns])
    y = np.array([anchor(n)[0] for n in ns])
    axes = np.stack(
        [anchor(n)[1] @ ims[n].cam_from_world().rotation.matrix() for n in ns]
    )
    train = np.arange(len(ns)) % 4 != 1
    test = ~train
    best = (-1, -np.inf)
    for i in np.flatnonzero(train):
        R = axes[i]
        for j in np.flatnonzero(train):
            ray = R @ (x[j] - x[i])
            den = ray @ ray
            if den < 1.0e-10 or np.linalg.norm(y[j] - y[i]) < 0.15:
                continue
            s = (y[j] - y[i]) @ ray / den
            if s <= 0:
                continue
            t = y[i] - s * R @ x[i]
            d, a = residual(R, t, s, x, y, axes)
            keep = train & (d < 0.35) & (a < 6.0)
            score = (keep.sum(), -np.median(d[train]))
            if score > best:
                best = score
                chosen = keep
    if best[0] < 3:
        return None
    R = Rotation.from_matrix(axes[chosen]).mean().as_matrix()
    dx = x[chosen] - x[chosen].mean(0)
    dy = y[chosen] - y[chosen].mean(0)
    s = np.sum((dx @ R.T) * dy) / np.sum(dx * dx)
    t = np.median(y[chosen] - s * x[chosen] @ R.T, axis=0)
    if s <= 0:
        return None
    d, a = residual(R, t, s, x, y, axes)
    check = (np.median(d[test]), np.median(a[test]))
    keep = (d < 0.55) & (a < 8)
    if check[0] > 0.38 or check[1] > 5 or keep.sum() < 5:
        return None
    return R, t, s, np.array(ns)[keep], list(map(float, check))


def boundary_mask(view):
    n = int(view.name[6:11])
    if n not in survey.index or survey.index[n] not in masks:
        return
    # The source mask was traced on distorted 960-pixel photos. Transform it
    # with the same lens calibration as the dense image.
    i = survey.index[n]
    w, h = data["wh"][i]
    K = data["K"][i].copy()
    outline = masks[i].reshape(-1, 2).astype("f8") * w / 960
    uv = cv.undistortPoints(
        outline[:, None], K, np.array([data["k1"][i], 0, 0, 0.0]), P=view.K
    ).reshape(-1, 2)
    mask = np.full(view.valid.shape, 255, "u1")
    cv.fillConvexPoly(mask, np.rint(uv).astype("i4"), 0)
    view.valid &= cv.erode(mask, np.ones((5, 5), "u1")) != 0


def process(label, path, place_data, use_wall_outlines=True):
    R, t, s, ns, check = place_data
    ns = np.array(sorted(ns))
    if len(ns) > 26:
        ns = ns[np.rint(np.linspace(0, len(ns) - 1, 26)).astype(int)]
    model = pc.Reconstruction(path)
    selected = set(ns)
    # Keep every original track when loading the chosen reference cameras.
    filtered_ids = [
        i for i in model.reg_image_ids() if int(model.image(i).name[6:11]) in selected
    ]

    class Selected:
        image = model.image
        camera = model.camera
        point3D = model.point3D

        def reg_image_ids(self):
            return filtered_ids

    names = [model.image(i).name for i in filtered_ids]
    directory = work / "dense" / label
    directory.mkdir(exist_ok=True, parents=True)
    views = calibrated_views(
        Selected(),
        [{"name": n, "file": n} for n in names],
        photos,
        directory / "frames",
        720 if label in ("Bay windows", "Side wall", "Entrance") else 512,
    )
    for view in views:
        boundary_mask(view)
    depths, stats = estimate_depth(
        views,
        directory,
        neighbors=4,
        threads=3,
        min_sources=1,
        tolerance=0.021,
        cycle=1.6,
    )
    # Backproject only corroborated depths. Two distinct cameras must support each TSDF voxel.
    for i, (view, depth) in enumerate(zip(views, depths)):
        if not view.valid.all():
            depth = np.array(depth)
            depth[~view.valid] = 0
            depths[i] = depth
    from wall_depth import augment

    planar = 0
    if use_wall_outlines:
        depths, planar = augment(views, depths, model, s)
    from planes import fill_depths

    depths = fill_depths(views, depths)
    from silhouette import crop, masks as silhouette_masks

    controls = silhouette_masks(label, model)
    depths = crop(views, depths, controls)
    vertices, faces, colors, info = fuse(
        views, depths, resolution=320 if controls else 224, min_views=2
    )
    if len(faces) < 60:
        raise ValueError("Insufficient supported mesh")
    if label == "Bay windows":
        from courtyard import carve

        faces = faces[carve(vertices, faces, model)]
        ids, inv = np.unique(faces, return_inverse=True)
        vertices, colors, faces = vertices[ids], colors[ids], inv.reshape(-1, 3)
    vertices, faces, colors, uv, atlas, texture = texture_mesh(
        vertices, faces, colors, views, depths, atlas_size=2048
    )
    world = (s * vertices @ R.T + t)[:, [0, 2, 1]] * [1, 1, -1]
    write_glb(directory / "surface.glb", world, faces, colors, uv, atlas)
    cameras = []
    for v in views:
        cameras.append(
            dict(
                n=int(v.name[6:11]),
                basis=(R @ v.R.T).tolist(),
                center=(s * R @ v.center + t).tolist(),
                K=v.K.tolist(),
                size=list(v.image.shape[1::-1]),
            )
        )
    summary = dict(
        label=label,
        model=str(path.relative_to(work)),
        frames=ns.tolist(),
        check=check,
        planar=int(planar),
        triangles=len(faces),
        coverage=np.mean([v["valid_fraction"] for v in stats["per_view"]]),
        textured=texture["texture_coverage"],
        cameras=cameras,
    )
    (directory / "result.json").write_text(
        json.dumps(summary, default=lambda value: value.item())
    )
    print("FINISHED", label, len(ns), len(faces), check, flush=True)


def run():
    cv.setNumThreads(1)
    available = {}
    for folder in ("sparse", "global"):
        for file in sorted((work / folder).glob("*/images.bin")):
            try:
                model = pc.Reconstruction(file.parent)
            except RuntimeError:
                continue
            ids = {int(i.name[6:11]) for i in model.images.values()}
            for label, (lo, hi) in blocks.items():
                ns = sorted(n for n in ids if lo <= n <= hi)
                if len(ns) < 5:
                    continue
                result = place(model, ns)
                if result:
                    quality = len(result[3]) / (1 + result[4][0] + 0.03 * result[4][1])
                    available.setdefault(label, []).append(
                        (quality, file.parent, result)
                    )
    from datum import fit

    site_model = work / "global/0"
    if (site_model / "images.bin").exists():
        m = pc.Reconstruction(site_model)
        R, t, s, err = fit(m)
        ns = {int(im.name[6:11]) for im in m.images.values()}
        for label, (lo, hi) in blocks.items():
            if hi > 203 and label != "Front return":
                continue
            nums = np.array(sorted(n for n in ns if lo <= n <= hi))
            if len(nums) >= 5:
                rot, shift = R, t
                if label == "Side wall":
                    from wall_controls import SIDE, raw
                    from courtyard import raw_rays
                    from level import rotation_to_up

                    ims = {int(im.name[6:11]): im for im in m.images.values()}
                    normals = []
                    for n, (portrait, pts) in SIDE.items():
                        ds = raw_rays(m, ims[n], raw(pts, portrait)) @ R.T
                        for a, b in [(0, 2), (1, 3)]:
                            normal = np.cross(ds[a], ds[b])
                            normals.append(normal / np.linalg.norm(normal))
                    up = np.linalg.svd(normals)[2][-1]
                    level = rotation_to_up(
                        up * np.sign(up[2]), np.array([0.0, 0.0, 1.0])
                    )
                    pivot = s * R @ ims[76].projection_center() + t
                    rot = level @ R
                    shift = level @ t + pivot - level @ pivot
                available[label] = [
                    (
                        1,
                        site_model,
                        (rot, shift, s, nums, [float(np.median(err)), None]),
                    )
                ]
        from courtyard import candidates, align

        for path, local in candidates():
            r, t, scale, err = align(local, m)
            nums = np.array(
                sorted(
                    int(im.name[6:11])
                    for im in local.images.values()
                    if 145 <= int(im.name[6:11]) <= 165
                )
            )
            available["Bay windows"] = [
                (1, path, (r, t, scale, nums, [float(np.median(err)), None]))
            ]
            break
    if (work / "dense/Bathroom/result.json").exists():
        from bath_window import alignment

        for file in sorted((work / "sparse").glob("*/images.bin")):
            model = pc.Reconstruction(file.parent)
            ns = {int(im.name[6:11]) for im in model.images.values()}
            if {932, 937, 938, 939, 940} <= ns and max(ns) - min(ns) < 30:
                R, t, s, check = alignment(model)
                available["Bathroom window"] = [
                    (1, file.parent, (R, t, s, np.array(sorted(ns)), check))
                ]
                break
    for label in blocks:
        if os.environ.get("HOUSE_BLOCKS") and label not in os.environ[
            "HOUSE_BLOCKS"
        ].split("|"):
            continue
        if (work / "dense" / label / "result.json").exists():
            continue
        for _, path, result in sorted(available.get(label, []), key=lambda c: -c[0]):
            print("DENSE", label, path, flush=True)
            try:
                process(label, path, result)
                break
            except (ValueError, RuntimeError) as err:
                print("REJECT", label, str(err), flush=True)


def replay():
    layout = json.loads((here / "layout.json").read_text())
    for label, saved in layout.items():
        placement = (
            np.array(saved["R"]),
            np.array(saved["t"]),
            saved["scale"],
            np.array(saved["frames"]),
            saved["check"],
        )
        process(label, work / saved["model"], placement, saved["wall_outlines"])


if __name__ == "__main__":
    if "--layout" in sys.argv:
        replay()
    else:
        run()

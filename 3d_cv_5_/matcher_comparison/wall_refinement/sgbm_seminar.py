"""Dense SGBM control: fuse occupied voxels from distinct rectified pairs, then filter with kNN."""

from concurrent.futures import ProcessPoolExecutor
import json
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from common import (
    CACHE_ROOT,
    DEST,
    ROOMS,
    EXCLUDED,
    Scene,
    calibration,
    site_points,
    trim,
    ZUP,
)
from stereo_house import views_for, select_pairs
from stereo import stereo_pair
from reconstruct import save

VOXEL = 0.02


def voxel_keys(w, pitch):
    a = np.floor(w / pitch).astype("i8") + 1048576
    return (a[:, 0] << 42) + (a[:, 1] << 21) + a[:, 2]


def run(label):
    folder = CACHE_ROOT / "seminar"
    folder.mkdir(exist_ok=True)
    file = folder / (label + ".npz")
    if file.exists():
        return
    rows = ROOMS[label]
    cams = {r["n"]: calibration(r) for r in rows}
    views = views_for("SIFT", rows, EXCLUDED, cams, 960)
    pairs = select_pairs(views, 4)
    keys = []
    xyz = []
    colors = []
    counts = []
    used = []
    for i, j in pairs:
        depth = stereo_pair(views[i], views[j])
        if depth is None:
            continue
        pos = []
        col = []
        for d, v in zip(depth, (views[i], views[j])):
            y, x = np.nonzero((d[::3, ::3] > 0.15) & (d[::3, ::3] < 17))
            y *= 3
            x *= 3
            valid = v.valid[y, x]
            x = x[valid]
            y = y[valid]
            r = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(v.K).T
            w = site_points(label, r * d[y, x, None] @ v.R + v.center)
            inside = (
                (abs(w[:, 0]) < 21)
                & (abs(w[:, 1]) < 35)
                & (w[:, 2] > -0.9)
                & (w[:, 2] < 10)
            )
            pos.append(w[inside])
            col.append(v.image[y, x][inside, ::-1])
        w = np.vstack(pos)
        rgb = np.vstack(col)
        if not len(w):
            continue
        ks, idx, cnt = np.unique(
            voxel_keys(w, VOXEL), return_inverse=True, return_counts=True
        )
        keys.append(ks)
        counts.append(cnt)
        xyz.append(np.stack([np.bincount(idx, weights=a) for a in w.T], 1))
        colors.append(np.stack([np.bincount(idx, weights=a) for a in rgb.T], 1))
        used.append((views[i].name, views[j].name))
    if not keys:
        np.savez(
            file,
            w=np.empty((0, 3), "f4"),
            rgb=np.empty((0, 3), "u1"),
            pairs=0,
            before=0,
        )
        return
    _, idx, votes = np.unique(
        np.concatenate(keys), return_inverse=True, return_counts=True
    )
    total = np.bincount(idx, weights=np.concatenate(counts))

    def mean(parts):
        return np.stack(
            [np.bincount(idx, weights=x) / total for x in np.vstack(parts).T], axis=1
        )[votes >= 2]

    w = mean(xyz)
    rgb = mean(colors)
    if len(w) > 9:
        dist = cKDTree(w).query(w, 9, workers=2)[0][:, 1:].mean(1)
        keep = dist < dist.mean() + 2 * dist.std()
        w, rgb = w[keep], rgb[keep]
    ids = np.arange(len(w))
    ids = trim(label, w, ids[:, None].repeat(3, 1))[:, 0]
    np.savez(
        file,
        w=w[ids].astype("f4"),
        rgb=rgb[ids].round().astype("u1"),
        pairs=len(used),
        before=int(total.sum()),
    )
    print(label, len(used), len(ids), flush=True)


def point_glb(path, chunks):
    scene = Scene("Dense SGBM · двухпарное слияние в вокселях")
    for label, (w, rgb) in chunks.items():
        if not len(w):
            continue
        v = w @ ZUP.T
        s = rgb.astype("f4") / 255
        linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
        scene.doc["materials"].append(
            dict(
                name=label,
                extensions={"KHR_materials_unlit": {}},
                pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=1),
            )
        )
        scene.doc["meshes"][0]["primitives"].append(
            dict(
                mode=0,
                material=len(scene.doc["materials"]) - 1,
                attributes=dict(
                    POSITION=scene.array(
                        v,
                        "<f4",
                        "VEC3",
                        5126,
                        min=v.min(0).tolist(),
                        max=v.max(0).tolist(),
                    ),
                    COLOR_0=scene.array(
                        np.c_[linear, np.ones(len(w))] * 65535,
                        "<u2",
                        "VEC4",
                        5123,
                        normalized=True,
                    ),
                ),
            )
        )
    scene.write(path)


if __name__ == "__main__":
    cv.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, ROOMS))
    chunks = {}
    report = {}
    for label in ROOMS:
        with np.load(CACHE_ROOT / "seminar" / (label + ".npz")) as d:
            chunks[label] = (d["w"], d["rgb"])
            report[label] = dict(
                pairs=int(d["pairs"]), samples=int(d["before"]), retained=len(d["w"])
            )
    save(DEST / "Dense_SGBM_pairs.ply", list(chunks.values()), VOXEL)
    point_glb(DEST / "Dense_SGBM_pairs.glb", chunks)
    (DEST / "sgbm_pairs.json").write_text(json.dumps(report, indent=2))

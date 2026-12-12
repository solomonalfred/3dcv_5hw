"""Fuse each 960-pixel SGBM run volumetrically, using the same site registration."""

import json
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np
from common import (
    CACHE_ROOT,
    DEST,
    ROOMS,
    EXCLUDED,
    Scene,
    calibration,
    corrected_row,
    site_points,
    trim,
    holdouts,
    SIZE,
)
from build import CONTROLS, site_ok
from stereo_house import views_for
from sweep import METHODS, directory, star_pair
from fusion import fuse
from texturing import texture_mesh
from package import camera


def compute(job):
    method, label = job
    root = CACHE_ROOT / "tsdf" / method
    root.mkdir(parents=True, exist_ok=True)
    file = root / (label + ".npz")
    if file.exists():
        return
    rows = ROOMS[label]
    cams = {r["n"]: calibration(r) for r in rows}
    views = views_for(
        method, rows, EXCLUDED, cams, 960, star_pair if method == "XFeatStar" else None
    )
    folder = directory(method, label)
    meta = json.loads((folder / "native.json").read_text())
    assert [v.name for v in views] == [p["name"] for p in meta["per_view"]]
    maps = []
    shapes = {
        int(n): np.asarray(s, "f4")
        for n, s in CONTROLS["silhouettes"].get(label, {}).items()
    }
    for i, v in enumerate(views):
        d = np.load(folder / f"depth_{i:06}.npy")
        d[~v.valid] = 0
        y, x = np.nonzero(d)
        w = (np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(v.K).T) * d[
            y, x, None
        ] @ v.R + v.center
        valid = site_ok(label, w, cams, shapes)
        d[y[~valid], x[~valid]] = 0
        maps.append(d)
    w, f, rgb, info = fuse(views, maps, resolution=320, min_views=2)
    w, f, rgb, uv, atlas, _ = texture_mesh(w, f, rgb, views, maps, atlas_size=2304)
    w = site_points(label, w)
    f = trim(label, w, f)
    ids, inv = np.unique(f, return_inverse=True)
    np.savez(
        file,
        w=w[ids].astype("f4"),
        f=inv.reshape(-1, 3).astype("u4"),
        uv=uv[ids],
        rgb=rgb[ids],
        atlas=np.frombuffer(atlas, "u1"),
        voxel=info["voxel_size"],
    )
    print("TSDF", method, label, len(f), flush=True)


def pack(method):
    scene = Scene(method + " / Dense SGBM + TSDF 320")
    held = holdouts(ROOMS)
    stats = {}
    for label, rows in ROOMS.items():
        with np.load(CACHE_ROOT / "tsdf" / method / (label + ".npz")) as d:
            scene.add(label, d["w"], d["f"], d["uv"], d["atlas"].tobytes(), d["rgb"])
            stats[label] = dict(faces=len(d["f"]), voxel_m=float(d["voxel"]))
        c = calibration(
            corrected_row(label, next(r for r in rows if r["n"] == held[label]))
        )
        camera(scene.doc, label, dict(basis=c["B"], center=c["C"], size=SIZE, K=c["K"]))
    scene.write(DEST / f"house_{method}_SGBM_TSDF.glb")
    (DEST / f"tsdf_{method}.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    cv.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(compute, [(m, l) for m in METHODS for l in ROOMS], chunksize=1))
        list(pool.map(pack, METHODS))

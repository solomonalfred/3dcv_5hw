"""Fresh method-conditioned stereo, two-view depth verification and TSDF fusion."""

import json
import sys
import cv2 as cv
import numpy as np
from build import (
    CACHE,
    HERE,
    OUT,
    CONTROLS,
    Scene,
    plan,
    points,
    matches,
    image,
    project,
    calibration,
    holdouts,
    site_ok,
    SIZE,
)

sys.path.insert(0, str(HERE.parent / "3DCV_House/source/photogrammetry"))
from package import camera
from room_bounds import clip
from stereo import View, estimate_depth, select_pairs
from match import DEVICE
from fusion import fuse
from texturing import texture_mesh


def rays(cam, pix):
    return cv.undistortPoints(pix[:, None], cam["K"], cam["D"]).reshape(-1, 2)


def views_for(method, rows, excluded, cams, width, pair_pixels=None):
    ns = [r["n"] for r in rows if r["n"] not in excluded]
    samples = {n: [] for n in ns}
    ids = {n: [] for n in ns}
    index = 0
    for i, ra in enumerate(rows):
        a = ra["n"]
        for rb in rows[i + 1 : i + 3]:
            b = rb["n"]
            if a in excluded or b in excluded:
                continue
            A, B = cams[a], cams[b]
            if pair_pixels is None:
                corr = matches(method, a, b)
                xy = [points(method, n)[corr[:, j]] for j, n in enumerate((a, b))]
            else:
                xy = pair_pixels(a, b)
            if len(xy[0]) < 12:
                continue
            norm = [rays(cam, p) for cam, p in zip((A, B), xy)]
            h = cv.triangulatePoints(A["P"], B["P"], norm[0].T, norm[1].T).T
            finite = abs(h[:, 3]) > 1e-10
            world = h[finite, :3] / h[finite, 3, None]
            good = np.ones(len(world), bool)
            for cam, p in zip((A, B), xy):
                pred, z = project(cam, world)
                good &= (
                    (np.linalg.norm(pred - p[finite], axis=1) < 2.5)
                    & (z > 0.15)
                    & (z < 50)
                )
            ra = world - A["C"]
            rb = world - B["C"]
            good &= (ra * rb).sum(1) < np.cos(np.deg2rad(1)) * np.linalg.norm(
                ra, axis=1
            ) * np.linalg.norm(rb, axis=1)
            cloud = world[good]
            point_ids = np.arange(index, index + len(cloud))
            index += len(cloud)
            for n in (a, b):
                samples[n].append(cloud)
                ids[n].append(point_ids)
    views = []
    for n in ns:
        if not ids[n]:
            continue
        cam = cams[n]
        K0 = cam["K"].copy()
        K0[:2, 2] -= 0.5
        K = cam["K"].copy()
        K[:2] *= width / 960
        K[:2, 2] -= 0.5
        mx, my = cv.initUndistortRectifyMap(
            K0, cam["D"], None, K, (width, width * 3 // 4), cv.CV_32FC1
        )
        img = cv.remap(image(n), mx, my, cv.INTER_LINEAR)
        mask = np.ones((720, 960), "u1")
        if len(cam["mirror"]):
            cv.fillConvexPoly(mask, np.rint(cam["mirror"]).astype("i4"), 0)
            mask = cv.erode(mask, np.ones((9, 9), "u1"))
        valid = cv.remap(mask, mx, my, cv.INTER_NEAREST) > 0
        views.append(
            View(
                f"frame_{n:05d}.jpg",
                cam["B"].T,
                cam["C"],
                K,
                img,
                valid,
                np.concatenate(ids[n]),
                np.concatenate(samples[n]),
            )
        )
    return views


def stereo_inputs(method, label, rows, excluded, out, variant):
    cams = {r["n"]: calibration(r) for r in rows}
    corrections = {}
    if variant == "pose":
        from pose_filter import adjust_cameras

        cams, corrections = adjust_cameras(method, rows, cams, excluded)
    enhanced = variant != "base"
    views = views_for(method, rows, excluded, cams, 640 if enhanced else 480)
    depth_dir = (
        CACHE
        / ("stereo_640_pose" if variant == "pose" else "stereo_640")
        / method
        / label
        if enhanced
        else out
    )
    metadata = depth_dir / "stereo.json"
    if enhanced and metadata.exists():
        stereo = json.loads(metadata.read_text())
        maps = [np.load(depth_dir / f"depth_{i:06d}.npy") for i in range(len(views))]
    else:
        maps, stereo = estimate_depth(
            views,
            depth_dir,
            neighbors=4 if enhanced else 3,
            threads=3,
            min_sources=1,
            tolerance=0.021,
            cycle=1.6,
        )
        if enhanced:
            metadata.write_text(json.dumps(stereo))
    return cams, corrections, views, depth_dir, stereo, maps


def compute(method, label, rows, excluded, out, variant):
    enhanced = variant != "base"
    cams, corrections, views, depth_dir, stereo, maps = stereo_inputs(
        method, label, rows, excluded, out, variant
    )
    added = 0
    if enhanced:
        from depth_filters import refine

        transfer = variant in ("multiview", "pose", "multiscale")
        shared = depth_dir / "transfer.npz"
        if transfer and shared.exists():
            with np.load(shared) as stored:
                maps = list(stored["depth"])
                added = int(stored["added"])
        else:
            maps, added = refine(views, maps, select_pairs(views, 4), transfer)
            if transfer:
                from match import save

                save(shared, depth=np.stack(maps), added=added)
    shapes = {
        int(n): np.asarray(s, "f4")
        for n, s in CONTROLS["silhouettes"].get(label, {}).items()
        if int(n) in cams
    }
    maps = [np.array(d) for d in maps]
    for v, d in zip(views, maps):
        d[~v.valid] = 0
        y, x = np.nonzero(d)
        rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(v.K).T
        cloud = (rays * d[y, x, None]) @ v.R + v.center
        ok = site_ok(label, cloud, cams, shapes)
        d[y[~ok], x[~ok]] = 0
    vertices, faces, col, _ = fuse(
        views, maps, resolution=256 if enhanced else 224, min_views=2
    )
    coarse_faces = 0
    if variant == "multiscale":
        from scipy.spatial import cKDTree

        coarse, tri, colors, details = fuse(views, maps, resolution=160, min_views=2)
        distance = cKDTree(vertices).query(coarse)[0][tri]
        voxel = details["voxel_size"]
        tri = tri[
            (distance.min(1) > 0.40 * voxel)
            & (np.median(distance, axis=1) > 1.05 * voxel)
        ]
        coarse_faces = len(tri)
        if coarse_faces:
            ids, ix = np.unique(tri, return_inverse=True)
            faces = np.vstack([faces, ix.reshape(-1, 3) + len(vertices)]).astype("u4")
            vertices = np.vstack([vertices, coarse[ids]])
            col = np.vstack([col, colors[ids]])
    if not len(faces):
        raise ValueError("No supported triangles")
    vertices, faces, col, uv, atlas, texture = texture_mesh(
        vertices, faces, col, views, maps, atlas_size=2304 if enhanced else 1536
    )
    np.savez(
        out / "mesh.npz",
        world=vertices,
        faces=faces,
        rgb=col,
        uv=uv,
        atlas=np.frombuffer(atlas, "u1"),
    )
    return dict(
        pairs=stereo["pairs"],
        depth_filter=variant,
        pose_adjustments=corrections,
        filter_device=DEVICE if enhanced else None,
        transferred_depth_samples=added,
        coarse_faces=coarse_faces,
        triangles=len(faces),
        textured=texture["texture_coverage"],
    )


def dense(method, variant="base"):
    from fcntl import flock, LOCK_EX

    locks = CACHE / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    suffix = "" if variant == "base" else "_" + variant
    tag = "LoMa_B128" if method == "LoMa" else method
    with (locks / (method + ".lock")).open("a") as lock:
        flock(lock, LOCK_EX)
        if (OUT / f"dense_{method}{suffix}.json").exists() and (
            OUT / f"house_{tag}_MVS{suffix}.glb"
        ).is_file():
            return
        _dense(method, variant)


def _dense(method, variant):
    suffix = "" if variant == "base" else "_" + variant
    rooms = plan()
    held = holdouts(rooms)
    excluded = set(held.values())
    scene = Scene(method + " MVS" + suffix)
    stats = {}
    for label, rows in rooms.items():
        out = CACHE / ("dense" + suffix) / method / label
        out.mkdir(exist_ok=True, parents=True)
        meta = out / "stats.json"
        if not meta.exists():
            try:
                info = compute(method, label, rows, excluded, out, variant)
            except (RuntimeError, ValueError) as err:
                expected = (
                    "No co-visible",
                    "Too few consistent",
                    "Too few valid measurements",
                    "No supported triangles",
                    "No connected",
                    "No observed",
                    "No surface",
                    "No valid surface",
                    "No supported surface",
                    "No supported zero",
                    "Insufficient supported",
                    "All candidate faces",
                )
                if not str(err).startswith(expected):
                    raise
                info = dict(triangles=0, reason=str(err))
            meta.write_text(json.dumps(info))
        stats[label] = json.loads(meta.read_text())
        if stats[label]["triangles"]:
            with np.load(out / "mesh.npz") as f:
                world = f["world"]
                faces = clip(label, world, f["faces"])
                stats[label]["triangles"] = len(faces)
                if len(faces):
                    used, indices = np.unique(faces, return_inverse=True)
                    world = world[used]
                    stats[label]["bounds"] = [
                        world.min(0).tolist(),
                        world.max(0).tolist(),
                    ]
                    scene.add(
                        label,
                        world,
                        indices.reshape(-1, 3),
                        f["uv"][used],
                        atlas=f["atlas"].tobytes(),
                        rgb=f["rgb"][used],
                    )
        ref = next(calibration(c) for c in rows if c["n"] == held[label])
        camera(
            scene.doc,
            label,
            dict(basis=ref["B"], center=ref["C"], size=SIZE, K=ref["K"]),
        )
        print(method, label, stats[label], flush=True)
    for vertices in CONTROLS["mirrors"]:
        scene.add(
            "Измеренное зеркало", np.asarray(vertices), np.array([[0, 1, 2], [0, 2, 3]])
        )
    tag = "LoMa_B128" if method == "LoMa" else method
    scene.write(OUT / f"house_{tag}_MVS{suffix}.glb")
    (OUT / f"dense_{method}{suffix}.json").write_text(json.dumps(stats, indent=2))


def dense_many(methods, variant):
    """Run up to two room-reconstruction processes, with separate runtime contexts."""
    import os
    import subprocess
    import time
    from pathlib import Path
    from match import NPOINTS

    suffix = "" if variant == "base" else "_" + variant
    todo = [m for m in methods if not (OUT / f"dense_{m}{suffix}.json").exists()]
    if len(todo) <= 1 or NPOINTS < 4096:
        for m in todo:
            dense(m, variant)
        return
    workers = max(1, min(2, int(os.getenv("HOUSE_DENSE_WORKERS", "2"))))
    pending = {}
    while todo or pending:
        for child, m in list(pending.items()):
            ret = child.poll()
            if ret is not None:
                del pending[child]
                if ret:
                    raise RuntimeError(
                        f"Surface reconstruction failed for {m}, {variant}, exit {ret}"
                    )
        available_kib = int(
            next(
                l.split()[1]
                for l in Path("/proc/meminfo").read_text().splitlines()
                if l.startswith("MemAvailable:")
            )
        )
        if (
            todo
            and len(pending) < workers
            and (not pending or available_kib > 6_000_000)
        ):
            m = todo.pop(0)
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(HERE / "stereo_house.py"),
                    "--variant",
                    variant,
                    m,
                ]
            )
            pending[child] = m
            if len(pending) == 1:
                time.sleep(3)
            continue
        if pending:
            time.sleep(0.8)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=["base", "filtered", "multiview", "pose", "multiscale"],
        default="base",
    )
    parser.add_argument(
        "methods", nargs="+", choices=["LoMa", "FlexGlue", "SIFT", "XFeat"]
    )
    args = parser.parse_args()
    dense_many(args.methods, args.variant)

"""Write a complete house for each matcher from the common registration and its new depth maps."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import cv2 as cv
import numpy as np
from common import (
    CACHE_ROOT,
    DEST,
    OUT,
    PREVIOUS,
    ROOMS,
    EXTERIOR,
    WALLS,
    Scene,
    ZUP,
    calibration,
    corrected_row,
    project,
    read,
    trim,
)
from wall_consensus import grid, PITCH, photo
from optics import mirror_parts, window_parts
from roof import roof_parts
from sweep import METHODS


def array(scene, idx):
    a = scene.doc["accessors"][idx]
    v = scene.doc["bufferViews"][a["bufferView"]]
    return (
        np.frombuffer(
            scene.payload,
            {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]],
            count=v["byteLength"] // {5123: 2, 5125: 4, 5126: 4}[a["componentType"]],
            offset=v["byteOffset"],
        )
        .reshape(a["count"], -1)
        .copy()
    )


def grid_mesh(scene, key, w, valid, tex, eye):
    h, k = valid.shape
    if h < 2 or k < 2:
        return 0
    a = np.arange(h * k).reshape(h, k)[:-1, :-1].ravel()
    f = np.vstack([np.c_[a, a + 1, a + k], np.c_[a + 1, a + k + 1, a + k]])
    f = f[valid.ravel()[f].all(1)]
    if not len(f):
        return 0
    pts = w.reshape(-1, 3)
    v = pts[f[:: max(1, len(f) // 256)]]
    orientation = np.median(
        np.sum(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) * (eye - v[:, 0]), axis=1)
    )
    if orientation < 0:
        f = f[:, ::-1]
    ids, inv = np.unique(f, return_inverse=True)
    uv = np.c_[(ids % k + 0.5) / k, (ids // k + 0.5) / h]
    ok, data = cv.imencode(".png", tex)
    if not ok:
        raise OSError("Texture encoding")
    scene.add(key, pts[ids], inv.reshape(-1, 3), uv, data.tobytes())
    return len(f)


def sample_support(s, valid, w):
    n = np.array(s["normal"])
    t = n[::-1] * [1, -1]
    x = np.rint((w[:, :2] @ t - s["u"][0]) / PITCH).astype("i4")
    y = np.rint((s["z"][1] - w[:, 2]) / PITCH).astype("i4")
    h, k = valid.shape
    hit = (
        (x >= 0)
        & (x < k)
        & (y >= 0)
        & (y < h)
        & valid[y.clip(0, h - 1), x.clip(0, k - 1)]
    )
    return hit, w[:, :2] @ n - s["offset"]


def aperture_votes(w, cams, bounds, normal, off):
    """Only carve near the back of glass seen by multiple cameras on the glass side."""
    n = np.array(normal)
    poly = np.asarray(bounds)
    dist = w @ n - off
    origin = poly.mean(0)
    ex = poly[1] - poly[0]
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    st = np.stack([ex, ey], axis=1)
    poly = (poly - origin) @ st
    points = (w - origin) @ st
    near = (np.abs(points) < np.abs(poly).max(0) + 0.48).all(1) & (abs(dist) < 0.38)
    votes = np.zeros(len(w), "u1")
    ids = np.flatnonzero(near)
    for c in cams:
        cdist = c["C"] @ n - off
        if abs(cdist) < 0.1:
            continue
        uu = ids[(dist[ids] * np.sign(cdist) < 0.005)]
        if not len(uu):
            continue
        param = cdist / (cdist - dist[uu])
        impact = c["C"] + (w[uu] - c["C"]) * param[:, None]
        uv, z = project(c, impact)
        seen = (z > 0.2) & (uv > 0).all(1) & (uv < [960, 720]).all(1)
        ii = uu[seen]
        pp = (impact[seen] - origin) @ st
        # The winding test respects non-rectangular edges and visible foreground objects.
        inside = np.zeros(len(pp), bool)
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            cross = (a[1] > pp[:, 1]) != (b[1] > pp[:, 1])
            xx = (
                (b[0] - a[0]) * (pp[cross, 1] - a[1]) / (b[1] - a[1]) + a[0]
                if b[1] != a[1]
                else np.empty(0)
            )
            inside[cross] ^= pp[cross, 0] < xx
        votes[ii] += inside
    return votes >= 2


def visible_mesh(label, w, f, panels, models, windows, base, stats):
    selected = np.zeros(len(w), bool)
    masked = np.zeros(len(w), bool)
    cams = [calibration(corrected_row(label, c)) for c in ROOMS[label]]
    if label in models:
        m = models[label]
        aperture_cams = [c for c in cams if c["n"] in m["frames"]]
        masked = aperture_votes(
            w, aperture_cams, m["boundary"], m["normal"], m["offset"]
        )
    if label == "Front return":
        for win in windows.values():
            for poly in win["boundaries"]:
                masked |= aperture_votes(
                    w,
                    [c for c in cams if 271 <= c["n"] <= 275],
                    poly,
                    win["normal"],
                    win["offset"],
                )
    for s, valid, tex in panels:
        if label not in s["labels"]:
            continue
        hit, d = sample_support(s, valid, w)
        if s["name"] in ("west_front", "porch", "east_front", "west_side") and base:
            # Shift only vertices next to directly observed plaster and evaluate the actual displacement.
            n = np.r_[s["normal"], 0.0]
            ok = hit & (abs(d) < 0.12)
            if ok.any():
                folded = w[ok].copy()
                w[ok] -= d[ok, None] * n
                stats.setdefault(s["name"], []).extend(d[ok].tolist())
        selected |= hit & (abs(d) < 0.035)
    faces = f[~(masked[f].any(1) | selected[f].all(1))]
    return trim(label, w, faces), int(masked[f].any(1).sum())


def pack(method):
    cv.setNumThreads(1)
    specs = json.loads((DEST / "planes.json").read_text())
    panels = []
    for s in specs:
        with np.load(CACHE_ROOT / "panels" / method / (s["name"] + ".npz")) as p:
            panels.append((s, p["valid"], p["texture"]))
    mirrors, models = mirror_parts()
    glass, windows = window_parts()
    roof, roof_info = roof_parts()
    scene = Scene(method)
    doc, blob = read(OUT / PREVIOUS)
    scene.doc = doc
    scene.payload = bytearray(blob)
    del blob
    doc["asset"]["generator"] = "COLMAP + " + method + " + Dense SGBM + RANSAC"
    doc["nodes"][0]["name"] = "Дом · " + method + " · 960 px"
    original = doc["meshes"][0]["primitives"]
    doc["meshes"][0]["primitives"] = []
    raw_stats = {}
    mask_count = 0
    added_faces = {}
    pruned = 0
    for p in original:
        label = doc["materials"][p["material"]]["name"]
        if label.startswith("Измеренное зеркало") or label in (
            "Фасад · upper_window",
            "Фасад · lower_window",
        ):
            continue
        if label in ROOMS:
            idx = p["attributes"]["POSITION"]
            w = array(scene, idx) @ ZUP
            f = array(scene, p["indices"]).reshape(-1, 3)
            remaining, count = visible_mesh(
                label, w, f, panels, models, windows, True, raw_stats
            )
            mask_count += count
            pruned += len(f) - len(remaining)
            if not len(remaining):
                continue
            v = (w @ ZUP.T).astype("<f4")
            a = doc["accessors"][idx]
            vinfo = doc["bufferViews"][a["bufferView"]]
            pos = vinfo["byteOffset"]
            scene.payload[pos : pos + v.nbytes] = v.tobytes()
            a.update(min=v.min(0).tolist(), max=v.max(0).tolist())
            p["indices"] = scene.array(remaining.ravel(), "<u4", "SCALAR", 5125)
        doc["meshes"][0]["primitives"].append(p)
    for label in ROOMS:
        root = CACHE_ROOT / "detail_mesh" / method / label
        tally = 0
        for n in json.loads((root / "frames.json").read_text()):
            with np.load(root / f"{n}.npz") as data:
                w, uv, f = data["w"], data["uv"], data["faces"]
            f, count = visible_mesh(
                label, w, f, panels, models, windows, False, raw_stats
            )
            mask_count += count
            if len(f) < 3:
                continue
            ids, inv = np.unique(f, return_inverse=True)
            pix = uv[ids] * [960, 720]
            lo = np.maximum(0, pix.min(0).astype(int) - 3)
            hi = np.minimum([960, 720], np.ceil(pix.max(0)).astype(int) + 3)
            if (hi <= lo).any():
                continue
            crop = photo(n)[lo[1] : hi[1], lo[0] : hi[0]]
            ok, jpeg = cv.imencode(".jpg", crop, [cv.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise OSError("JPEG")
            scene.add(
                f"{label} / SGBM {n}",
                w[ids],
                inv.reshape(-1, 3),
                (pix - lo) / (hi - lo),
                jpeg.tobytes(),
            )
            doc["images"][-1]["mimeType"] = "image/jpeg"
            tally += len(f)
        added_faces["depth_" + label] = tally
    for s, valid, tex in panels:
        if not valid.any():
            continue
        w = grid(s)
        # The camera on the observed side of the plane determines mesh winding.
        eyes = np.array(
            [corrected_row(s["labels"][0], r)["center"] for r in ROOMS[s["labels"][0]]]
        )
        eye = np.median(eyes, axis=0)
        added_faces[s["name"]] = grid_mesh(
            scene, "Wall / " + s["name"], w, valid, tex, eye
        )
    for part in roof + glass + mirrors:
        key = part["name"]
        added_faces[key] = grid_mesh(
            scene, key, part["w"], part["ok"], part["tex"], part["eye"]
        )
        if added_faces[key] and key.startswith(("glass_", "mirror_")):
            mat = doc["materials"][-1]
            mat.pop("extensions", None)
            pbr = mat["pbrMetallicRoughness"]
            pbr.update(
                metallicFactor=0.15 if key.startswith("glass_") else 0.65,
                roughnessFactor=0.12,
            )
            mat["emissiveTexture"] = dict(pbr["baseColorTexture"])
            mat["emissiveFactor"] = [0.55] * 3
            if key.startswith("mirror_"):
                mat["extras"] = models[key.removeprefix("mirror_")]
    doc["extras"] = dict(
        matcher=method,
        working_image_size=[960, 720],
        sparse_budget=4096,
        mirror_model=models,
        window_model=windows,
    )
    file = DEST / f"house_{method}_SGBM_walls.glb"
    scene.write(file)
    stats = dict(
        method=method,
        file=file.name,
        removed_or_replaced_base_faces=pruned,
        aperture_faces_culled=mask_count,
        straightened={
            key: dict(
                vertices=len(x),
                rms_before_m=float(np.sqrt(np.mean(np.square(x)))),
                rms_after_projection_m=0.0,
            )
            for key, x in raw_stats.items()
        },
        new_faces=added_faces,
        windows=windows,
        mirrors=models,
        roof=roof_info,
    )
    (DEST / f"geometry_{method}.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False)
    )
    print("Packed", method, sum(added_faces.values()), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(pack, METHODS))

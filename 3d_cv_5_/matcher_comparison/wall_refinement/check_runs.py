"""Reopen GLBs, test the footprint, render the same cameras, and export comparable point clouds."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import (
    BASE,
    CACHE_ROOT,
    DEST,
    OUT,
    PREVIOUS,
    WALLS,
    ROOMS,
    EXTERIOR,
    ZUP,
    holdouts,
    read,
    unpack,
    render,
    corrected_row,
    outside,
)
from compare import score_image, view
from reconstruct import save
from sweep import METHODS

DT = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])


def ply(path):
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if line.startswith(b"element vertex"):
                count = int(line.split()[-1])
            if line == b"end_header\n":
                break
            if not line:
                raise ValueError(path)
        v = np.fromfile(f, dtype=DT, count=count)
        assert len(v) == count and not f.read(1) and np.isfinite(v["xyz"]).all()
    return v


def walls(v):
    specs = {s["name"]: s for s in json.loads((DEST / "planes.json").read_text())}
    result = {}
    for k in ("west_front", "west_side", "porch", "east_front"):
        s = specs[k]
        n = np.array(s["normal"])
        t = n[::-1] * [1, -1]
        w = v["xyz"]
        u = w[:, :2] @ t
        z = w[:, 2]
        # Fixed wall elevations for both runs; openings remain part of the denominator.
        z0, z1 = 0.3, 4.2
        roi = (
            (abs(w[:, :2] @ n - s["offset"]) < 0.045)
            & (u > s["u"][0])
            & (u < s["u"][1])
            & (z > z0)
            & (z < z1)
        )
        rgb = v["rgb"][roi].astype("i2")
        r, g, b = rgb.T
        color = (r > b + 21) & (g > b + 9) & (r > g - 7)
        q = np.stack([u[roi][color] - s["u"][0], z[roi][color] - z0], axis=1)
        area = (s["u"][1] - s["u"][0]) * (z1 - z0)

        def unique(step):
            uv = np.floor(q / step).astype("i8")
            return len(np.unique((uv[:, 0] << 32) + uv[:, 1]))

        bins = unique(0.015)
        result[k] = dict(
            area_m2=area,
            occupied_15mm=bins,
            surface_samples_per_m2=bins / area,
            coverage_10cm=unique(0.10)
            / (np.ceil((s["u"][1] - s["u"][0]) / 0.10) * np.ceil((z1 - z0) / 0.10)),
        )
    return result


def colors(part, used):
    _, uv, col, tex, *_ = part
    if not tex.size:
        return np.full((len(used), 3), 155, "u1")
    u = uv[used]
    colors = tex[
        (u[:, 1] * len(tex)).astype(int).clip(0, len(tex) - 1),
        (u[:, 0] * tex.shape[1]).astype(int).clip(0, tex.shape[1] - 1),
    ].copy()
    s = col[used]
    shaded = (s < 0.99999).any(1)
    s = s[shaded]
    colors[shaded] = (
        np.rint(
            255 * np.where(s <= 0.0031308, 12.92 * s, 1.055 * s ** (1 / 2.4) - 0.055)
        )
        .clip(0, 255)
        .astype("u1")
    )
    return colors


def camera_sets():
    held = holdouts(ROOMS)
    sets = {
        "control17": {
            l: next(r for r in rows if r["n"] == held[l]) for l, rows in ROOMS.items()
        },
        "extra12": json.loads((BASE / "extra_views.json").read_text()),
        "facade3": {
            l: next(r for r in ROOMS[l] if r["n"] == n)
            for l, n in [("Entrance", 4), ("Side wall", 75), ("Bay windows", 155)]
        },
    }
    return sets


def true_side_row(row):
    reg = json.loads((DEST / "walkway_registration.json").read_text())["transform"]
    rot = np.asarray(reg["rotation"])
    cen = np.asarray(row["center"])
    return dict(
        row,
        center=reg["scale"] * rot @ cen + reg["translation"],
        basis=rot @ row["basis"],
    )


def check(path):
    path = Path(path)
    baseline = path.name == PREVIOUS
    doc, blob = read(path)
    del blob
    labels = [
        doc["materials"][p["material"]]["name"] for p in doc["meshes"][0]["primitives"]
    ]
    geom = unpack(path)
    assert len(geom) == len(labels)
    lookup = {s["name"]: s for s in json.loads((DEST / "planes.json").read_text())}
    chunks = []
    bad = 0
    face_count = 0
    bad_by_group = {}
    insides = 0
    for name, p in zip(labels, geom):
        xyz = p[0] @ ZUP
        faces = np.vstack(p[-2:])
        face_count += len(faces)
        used = np.unique(faces)
        label = name.split(" / SGBM")[0]
        if name.startswith("Wall / "):
            label = lookup[name.removeprefix("Wall / ")]["labels"][0]
        if name.startswith("mirror_"):
            label = name.removeprefix("mirror_")
        if label in ROOMS and label not in EXTERIOR:
            front, side = outside(xyz, faces, WALLS)
            nb = int((front | side).sum())
            bad += nb
            insides += len(faces)
            if nb:
                bad_by_group[name] = nb
        if not baseline:
            chunks.append((xyz[used], colors(p, used)))
    plypath = path.with_suffix(".ply")
    if not baseline:
        save(plypath, chunks, 0.015)
        del chunks
    pp = ply(plypath)
    stats = dict(
        glb=path.name,
        ply=plypath.name,
        triangles=face_count,
        interior_faces=insides,
        crossing_boundary=bad,
        crossings=bad_by_group,
        cameras=len(doc["cameras"]),
        points=len(pp),
        walls=walls(pp),
    )
    del pp, doc
    shots = DEST / "views"
    shots.mkdir(exist_ok=True)
    for group, rows in camera_sets().items():
        metrics = {}
        for label, row in rows.items():
            if label == "Side wall" and path.stem.endswith(("_v3", "_v4")):
                row = true_side_row(row)
            pos, ref, valid = view(corrected_row(label, row))
            im, _ = render(geom, *pos)
            metrics[label] = dict(
                n=row["n"], **score_image(np.asarray(im), ref, valid)[0]
            )
            if group == "facade3" or (
                group == "extra12"
                and label
                in ("Sitting room", "Entrance", "Living room", "Side wall", "Bathroom")
            ):
                im.save(shots / f"{path.stem}_{row['n']}.jpg", quality=92)
                if baseline:
                    Image.fromarray(ref).save(
                        shots / f"photo_{row['n']}.jpg", quality=96
                    )
        stats[group] = metrics
        stats[group + "_median"] = float(
            np.median([v["photo_agreement"] for v in metrics.values()])
        )
    (DEST / (path.stem + "_checked.json")).write_text(
        json.dumps(stats, indent=2, ensure_ascii=False)
    )
    print(
        path.stem,
        stats["points"],
        stats["extra12_median"],
        bad,
        bad_by_group,
        flush=True,
    )


if __name__ == "__main__":
    import sys

    group = sys.argv[1] if len(sys.argv) > 1 else "walls"
    files = [DEST / f"house_{m}_SGBM_{group}.glb" for m in METHODS]
    if group == "walls":
        files.insert(0, OUT / PREVIOUS)
    if group == "v3":
        files = [DEST / f"house_{m}_COLMAP_walkway_v3.glb" for m in METHODS]
    if group == "v4":
        files = [DEST / "house_FlexGlue_COLMAP_walkway_v4.glb"]
    if group == "guided":
        files = [DEST / "house_FlexGlue_SGBM_guided.glb"]
    cv.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(check, files))

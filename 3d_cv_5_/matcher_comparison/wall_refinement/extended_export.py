"""Pack complete house variants and compare the exported geometry from the same withheld cameras."""

import json
import sys
import cv2 as cv
import numpy as np
from common import DEST, ZUP, Scene, read, unpack, render
from extended_views import JOBS, CACHE, OUTDIR, cameras, view
from package import camera
from check_runs import colors, ply
from reconstruct import save
from PIL import Image

BASEFILE = DEST / "house_FlexGlue_COLMAP_walkway_v4.glb"
TESTS = {
    "rear_bay": [152, 155, 162],
    "rear_garden": [137, 144, 177],
    "front_roof": [2, 4, 33],
    "front_return": [272],
    "living": [367, 386, 399],
    "hall": [285, 305],
    "peach": [856, 876, 878],
    "green": [838],
    "study": [713, 726],
    "kitchen": [474, 497],
}
NAMES = {
    "rear_bay": "Задняя стена",
    "rear_garden": "Двор и мощение",
    "front_roof": "Верх фасада",
    "front_return": "Фасад у входа",
    "living": "Большая гостиная",
    "hall": "Холл",
    "peach": "Персиковая спальня",
    "green": "Зелёная спальня",
    "study": "Кабинет",
    "kitchen": "Кухня",
}
# Visible semantic regions in upright, undistorted 320px reference images.
POLYS = {
    ("rear_bay", 152): {
        "rear_wall": [(109, 37), (218, 37), (230, 197), (108, 240)],
        "roof_edge": [(108, 27), (223, 26), (225, 36), (109, 39)],
        "pavement": [(107, 281), (207, 261), (237, 316), (94, 317)],
    },
    ("rear_bay", 155): {
        "rear_wall": [(114, 60), (221, 50), (235, 207), (116, 259)],
        "roof_edge": [(111, 47), (225, 41), (226, 49), (113, 58)],
    },
    ("rear_bay", 162): {
        "rear_wall": [(156, 99), (204, 70), (207, 191), (149, 199)],
        "roof_overhang": [(122, 51), (146, 12), (170, 7), (151, 40)],
        "pavement": [
            (143, 212),
            (208, 242),
            (237, 271),
            (237, 317),
            (161, 317),
            (114, 252),
        ],
    },
    ("rear_garden", 177): {
        "canopy": [(2, 3), (108, 2), (113, 96), (3, 110)],
        "pavement": [(90, 202), (230, 179), (236, 317), (78, 316)],
    },
    ("front_roof", 4): {
        "upper_facade": [(111, 55), (156, 35), (201, 54), (198, 97), (117, 98)],
        "roof_edge": [(201, 70), (282, 67), (281, 76), (202, 77)],
    },
    ("front_return", 272): {
        "upper_facade": [(126, 33), (191, 53), (200, 113), (116, 128)],
        "roof_edge": [(63, 1), (87, 1), (201, 38), (190, 46)],
    },
    ("living", 386): {"room_wall": [(179, 28), (227, 15), (231, 153), (179, 139)]},
    ("peach", 876): {"room_wall": [(17, 9), (205, 9), (200, 50), (42, 48)]},
    ("green", 838): {"room_wall": [(21, 28), (107, 33), (109, 61), (27, 65)]},
}


def outfile(mode):
    return OUTDIR / ("house_" + mode + ".glb")


def add_mesh(scene, job, mode):
    root = CACHE / job / "mesh"
    faces = 0
    for p in sorted(root.glob(mode + "_*.npz")):
        with np.load(p) as z:
            scene.add(
                f"{NAMES[job]} / multiview {p.stem}",
                z["w"],
                z["f"],
                z["uv"],
                z["atlas"].tobytes(),
            )
            scene.doc["images"][-1]["mimeType"] = "image/jpeg"
            faces += len(z["f"])
    return faces


def pack(mode):
    doc, blob = read(BASEFILE)
    scene = Scene(mode)
    scene.doc = doc
    scene.payload = bytearray(blob)
    del blob
    counts = {}
    for job in JOBS:
        counts[job] = add_mesh(scene, job, "strict" if mode == "strict" else "verified")
        if mode in ("planes", "roof", "five_views"):
            from extended_planes import add

            counts[job] += add(scene, job)
        if mode in ("roof", "five_views") and job == "front_roof":
            from extended_roof import add

            counts[job] += add(scene)
            if mode == "five_views":
                from extended_tracks import add as add_tracks

                counts[job] += add_tracks(scene)
        ns = {
            "rear_bay": [152, 162],
            "rear_garden": [177],
            "front_roof": [4],
            "peach": [876],
            "green": [838],
        }.get(job, [])
        if ns:
            cs = cameras(job, 320)
            for n in ns:
                K0, K, rad, R, c, _, _ = cs[n]
                camera(
                    doc,
                    NAMES[job] + f" · кадр {n}",
                    dict(basis=R.T, center=c, K=K, size=(320, 240)),
                )
    doc["nodes"][0]["name"] = "Дом · " + mode
    doc["extras"]["extended_mvs"] = counts
    scene.write(outfile(mode))
    print(mode, counts, flush=True)


def score(im, d, ref, valid):
    eq = abs(im.astype("i2") - ref.astype("i2")).mean(2) <= 25
    covered = np.isfinite(d) & valid
    return dict(
        pixels=int(valid.sum()),
        coverage=float(covered.sum() / valid.sum()),
        agreement=float((covered & eq).sum() / valid.sum()),
    )


def audit(mode):
    p = BASEFILE if mode == "previous" else outfile(mode)
    geom = unpack(p)
    scores = {}
    regions = {}
    if mode != "previous":
        chunks = []
        for part in geom:
            used = np.unique(np.vstack(part[-2:]))
            chunks.append((part[0][used] @ ZUP, colors(part, used)))
        save(p.with_suffix(".ply"), chunks, 0.015)
        del chunks
        count = len(ply(p.with_suffix(".ply")))
    else:
        count = len(ply(p.with_suffix(".ply")))
    for job, ns in TESTS.items():
        cs = cameras(job, 320)
        for n in ns:
            if n not in cs:
                continue
            v = view(n, cs[n], 320)
            im, z = render(
                geom, ZUP @ v.center, ZUP @ v.R.T, v.K, 320, 240, return_depth=True
            )
            im = np.asarray(im)
            ref = v.image[:, :, ::-1].copy()
            key = job + "/" + str(n)
            scores[key] = score(im, z, ref, v.valid)
            for label, poly in POLYS.get((job, n), {}).items():
                portrait = n != 4
                mask = np.zeros((320, 240) if portrait else (240, 320), "u1")
                cv.fillPoly(mask, [np.int32(poly)], 1)
                if portrait:
                    mask = cv.rotate(mask, cv.ROTATE_90_COUNTERCLOCKWISE)
                m = mask.astype(bool) & v.valid
                regions[key + "/" + label] = score(im, z, ref, m)
            root = CACHE / "inspection" / mode
            root.mkdir(exist_ok=True, parents=True)
            out = Image.fromarray(im)
            if n != 4:
                out = out.transpose(Image.Transpose.ROTATE_270)
            out.save(root / f"{job}_{n}.jpg", quality=93)
    stats = dict(
        points=count,
        faces=sum(len(a[-2]) + len(a[-1]) for a in geom),
        whole=scores,
        regions=regions,
    )
    (OUTDIR / (mode + "_audit.json")).write_text(json.dumps(stats, indent=2))
    print(
        mode,
        "faces",
        stats["faces"],
        "points",
        count,
        "agreement",
        np.median([s["agreement"] for s in scores.values()]),
        flush=True,
    )


if __name__ == "__main__":
    a, m = sys.argv[1:]
    if a == "pack":
        pack(m)
    elif a == "audit":
        audit(m)

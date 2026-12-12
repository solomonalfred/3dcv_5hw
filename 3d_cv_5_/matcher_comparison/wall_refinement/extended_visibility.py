"""Remove old overlapping triangles only with consistent camera free-space evidence."""

import json
import sys
import cv2 as cv
import numpy as np
from common import ZUP, Scene, read
from site_registered import compact
from extended_mesh import load_views, project
from extended_views import JOBS, CACHE, OUTDIR
from extended_export import outfile
from pack_house import array

PITCH = 0.045
SHIFT = 1024


def keys(w):
    g = np.rint(w / PITCH).astype("i8") + SHIFT
    return (g[:, 0] << 22) + (g[:, 1] << 11) + g[:, 2]


def space(k):
    return PITCH * (np.column_stack((k >> 22, (k >> 11) & 2047, k & 2047)) - SHIFT)


def eligible(name):
    return not (
        name.startswith(
            (
                "Walkway",
                "walkway_",
                "Roof /",
                "gable_",
                "Measured /",
                "Five views /",
                "glass_",
                "mirror_",
                "Фасад ·",
                "eave_",
                "Верх фасада",
                "Стена",
            )
        )
        or name in ("Side wall",)
        or name.startswith("Side wall /")
    )


def run(base="five_views"):
    d, b = read(outfile(base))
    s = Scene("Visibility")
    s.doc = d
    s.payload = bytearray(b)
    del b
    observed = []
    items = []
    for p in d["meshes"][0]["primitives"]:
        name = d["materials"][p["material"]]["name"]
        if not eligible(name):
            continue
        pos = array(s, p["attributes"]["POSITION"]) @ ZUP
        key = keys(pos)
        observed.append(np.unique(key))
        items.append((p, name, key))
    domain = np.unique(np.concatenate(observed))
    w = space(domain)
    sup = np.zeros(len(w), "u2")
    free = sup.copy()
    best = np.zeros(len(w), "u1")
    for job in JOBS:
        vs = load_views(job)
        local = np.zeros(len(w), "u1")
        for n, v, dep in vs:
            if max(abs(v.center)) > 32 or (job == "rear_garden" and n < 133):
                continue
            # The minimum of the depth neighbourhood prevents carving across a foreground edge or a gap.
            valid = dep > 0
            near = cv.erode(np.asarray(dep), np.ones((5, 5), "u1"))
            for start in range(0, len(w), 50000):
                stop = min(start + 50000, len(w))
                sl = slice(start, stop)
                q = w[sl]
                uv, z = project(v, q)
                x, y = np.rint(uv).astype("i4").T
                h, k = dep.shape
                ok = (
                    (z > 0.2) & (z < 10) & (x > 3) & (y > 3) & (x < k - 4) & (y < h - 4)
                )
                ids = np.flatnonzero(ok)
                xx = x[ids]
                yy = y[ids]
                zz = z[ids]
                dd = dep[yy, xx]
                low = near[yy, xx]
                keep = (dd > 0.15) & (abs(dd - zz) < (0.068 + 0.019 * zz))
                sup[start + ids[keep]] += 1
                clear = (low > zz + 0.17 + 0.055 * zz) & (dd < 15)
                local[start + ids[clear]] += 1
        free += local
        best = np.maximum(best, local)
    contradict = (best >= 3) & (free >= 4) & (sup == 0)
    removed = {}
    drop = set()
    for p, name, ks in items:
        f = array(s, p["indices"]).reshape(-1, 3)
        bad = contradict[np.searchsorted(domain, ks)]
        keep = ~bad[f].all(1)
        if keep.all():
            continue
        removed[name] = int((~keep).sum())
        if not keep.any():
            drop.add(id(p))
            continue
        p["indices"] = s.array(f[keep].ravel(), "<u4", "SCALAR", 5125)
    d["meshes"][0]["primitives"] = [
        p for p in d["meshes"][0]["primitives"] if id(p) not in drop
    ]
    compact(s)
    d["extras"]["free_space_faces_removed"] = sum(removed.values())
    s.write(outfile("visibility"))
    (OUTDIR / "visibility_carving.json").write_text(
        json.dumps(
            {
                "base": base,
                "removed": removed,
                "totals": {
                    "faces": sum(removed.values()),
                    "unique_voxels": len(domain),
                    "contradicted_voxels": int(contradict.sum()),
                },
            },
            indent=2,
        )
    )
    print("Carved", sum(removed.values()), "faces", flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

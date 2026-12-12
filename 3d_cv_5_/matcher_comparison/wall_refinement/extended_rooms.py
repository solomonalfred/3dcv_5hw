"""Use the multi-view bedroom masks to resolve front-to-back conflicts along photographed rays."""

import json
import cv2 as cv
import numpy as np
from common import ZUP, read, Scene
from extended_visibility import keys, space, eligible
from extended_views import CACHE, OUTDIR, cameras, view
from extended_jambs import add
from extended_export import outfile
from extended_mesh import project
from pack_house import array
from site_registered import compact


def run():
    doc, blob = read(outfile("visibility"))
    s = Scene("Registered house")
    s.doc = doc
    s.payload = bytearray(blob)
    del blob
    observed = []
    items = []
    for p in doc["meshes"][0]["primitives"]:
        name = doc["materials"][p["material"]]["name"]
        if not eligible(name) or name.startswith(("Five views", "Measured")):
            continue
        pos = array(s, p["attributes"]["POSITION"]) @ ZUP
        near = (
            (pos[:, 2] > 3.15)
            & (pos[:, 2] < 7.35)
            & (pos[:, 0] > -9)
            & (pos[:, 0] < 3)
            & (pos[:, 1] > 2)
            & (pos[:, 1] < 14)
        )
        if not near.any():
            continue
        ks = keys(pos[near])
        observed.append(np.unique(ks))
        items.append((p, name, ks, near))
    dom = np.unique(np.concatenate(observed))
    w = space(dom)
    bad = np.zeros(len(w), bool)
    root = CACHE / "jambs"
    details = json.loads((OUTDIR / "interior_trim_lines.json").read_text())
    for job, params in details.items():
        normal = np.array(params["normal"])
        off = params["offset"]
        rows = cameras(job, 960)
        votes = np.zeros(len(w), "u1")
        for n in params.get("cells", {}):
            cam = view(int(n), rows[int(n)], 960)
            with np.load(root / f"{job}_{n}.npz") as d:
                mask = cv.erode(d["good"].astype("u1"), np.ones((3, 3), "u1"))
            pix, z = project(cam, w)
            u, v = np.rint((pix - 1) / 3).astype("i4").T
            h, k = mask.shape
            ok = (
                (z > 0.2)
                & (u > 0)
                & (u < k - 1)
                & (v > 0)
                & (v < h - 1)
                & (mask[v.clip(0, h - 1), u.clip(0, k - 1)] > 0)
            )
            den = (w - cam.center) @ normal
            t = (off - cam.center @ normal) / np.where(abs(den) > 0.01, den, np.inf)
            votes += ok & (t > 1) & ((t - 1) * z > 0.16)
        bad |= votes >= 2
    removed = 0
    drop = set()
    for p, name, ks, near in items:
        f = array(s, p["indices"]).reshape(-1, 3)
        contradicted = np.zeros(len(near), bool)
        contradicted[near] = bad[np.searchsorted(dom, ks)]
        keep = ~contradicted[f].all(1)
        if keep.all():
            continue
        removed += int((~keep).sum())
        if not keep.any():
            drop.add(id(p))
            continue
        p["indices"] = s.array(f[keep].ravel(), "<u4", "SCALAR", 5125)
    doc["meshes"][0]["primitives"] = [
        p for p in doc["meshes"][0]["primitives"] if id(p) not in drop
    ]
    added = add(s)
    compact(s)
    doc["nodes"][0]["name"] = "Дом · фасад, двор и комнаты"
    doc["extras"]["room_trim_faces"] = added
    doc["extras"]["room_ray_conflicts_removed"] = removed
    s.write(outfile("room_walls"))
    print("Room wall faces", added, "visibility conflicts removed", removed, flush=True)


if __name__ == "__main__":
    run()

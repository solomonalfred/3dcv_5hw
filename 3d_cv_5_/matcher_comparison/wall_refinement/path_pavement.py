"""Fuse walkway depth outside the facade and verify the pavement on unused camera views."""

import json
import cv2 as cv
import numpy as np
from common import DEST, Scene, ZUP, read, project
from guided_walkway import Refined
from track_refine import NEW
from west_survey import photo_views
from fusion import fuse
from texturing import texture_mesh
from pack_house import array
from site_registered import compact
from walkway import raw


def run():
    cv.setNumThreads(1)
    survey = Refined()
    vs = photo_views(survey)
    ds = []
    for i, v in enumerate(vs):
        d = np.load(NEW / f"depth_{i:06}.npy")
        y, x = np.nonzero(d)
        w = (np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(v.K).T) * d[
            y, x, None
        ] @ v.R + v.center
        # The ground belongs to the survey on the street side of the house. Keep
        # the small height band containing the paving, outdoor chairs and wall base.
        a, b, z = w.T
        ok = (
            (a > -12.3)
            & (a < -7.99)
            & (b > -3.1)
            & (b < 13.2)
            & (z > -0.95)
            & (z < 1.28)
        )
        d[y[~ok], x[~ok]] = 0
        ds.append(d)
    w, f, rgb, info = fuse(vs, ds, resolution=360, min_views=2)
    w, f, rgb, uv, atlas, _ = texture_mesh(w, f, rgb, vs, ds, atlas_size=2304)
    name = "house_FlexGlue_COLMAP_walkway_v3"
    doc, blob = read(DEST / (name + ".glb"))
    scene = Scene("Дорожка")
    scene.doc = doc
    scene.payload = bytearray(blob)
    del blob
    # Guard the two glass panes using their physical coordinates. This rejects
    # stereo outliers inside the measured opening from either viewing side.
    spec = json.loads((DEST / "guided_survey.json").read_text())
    win = spec["window"]
    n = np.asarray(win["normal"])
    off = win["offset"]
    ref = survey.camera(93)
    pane = np.zeros((720, 960), "u1")
    for poly in [
        [(8.4, 75), (24.5, 71.5), (22.5, 134), (3.8, 135)],
        [(36, 69), (54.5, 65.8), (54.2, 132.5), (35, 133.7)],
    ]:
        cv.fillPoly(pane, [raw(93, poly).astype("i4")], 1)
    cleaned = 0
    for p in doc["meshes"][0]["primitives"]:
        label = doc["materials"][p["material"]]["name"]
        if not (
            label == "Side wall"
            or label.startswith(("Side wall /", "Walkway / foundation"))
        ):
            continue
        pos = array(scene, p["attributes"]["POSITION"]) @ ZUP
        dist = pos @ n - off
        near = abs(dist) < 0.3
        projected = pos[near] - dist[near, None] * n
        camuv, dep = project(ref, projected)
        x, y = np.floor(np.clip(camuv, -1e5, 1e5)).astype("i4").T
        inside = (
            (dep > 0)
            & (x >= 0)
            & (x < 960)
            & (y >= 0)
            & (y < 720)
            & (pane[y.clip(0, 719), x.clip(0, 959)] > 0)
        )
        bad = np.zeros(len(pos), bool)
        bad[np.flatnonzero(near)[inside]] = True
        faces = array(scene, p["indices"]).reshape(-1, 3)
        keep = bad[faces].sum(1) < 2
        if keep.any() and not keep.all():
            cleaned += int((~keep).sum())
            p["indices"] = scene.array(faces[keep].ravel(), "<u4", "SCALAR", 5125)
    scene.add("Walkway / pavement and outdoor objects", w, f, uv, atlas, rgb)
    doc["nodes"][0]["name"] = "Дом · стена и дорожка · FlexGlue"
    doc["extras"]["pavement"] = dict(
        faces=len(f), voxel_m=info["voxel_size"], glass_faces_removed=cleaned
    )
    compact(scene)
    scene.write(DEST / "house_FlexGlue_COLMAP_walkway_v4.glb")
    (DEST / "pavement.json").write_text(json.dumps(doc["extras"]["pavement"], indent=2))
    print(doc["extras"]["pavement"], flush=True)


if __name__ == "__main__":
    run()

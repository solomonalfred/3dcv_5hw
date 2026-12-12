"""Replace conflicting meshes at the west elevation and include an inspection camera along the path."""

import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2 as cv
from common import DEST, ROOMS, EXTERIOR, WALLS, ZUP, Scene, read, outside
from pack_house import array, grid_mesh
from wall_consensus import grid
from sweep import METHODS
from west_survey import AREA, Survey
from package import camera


def parts(geom, w):
    n = np.asarray(geom["normal"])
    t = n[::-1] * [1, -1]
    pitch = geom["pitch"]
    x = np.rint((w[:, :2] @ t - geom["u"][0]) / pitch).astype("i4")
    y = np.rint((geom["z"][1] - w[:, 2]) / pitch).astype("i4")
    return x, y, w[:, :2] @ n - geom["offset"]


def clean(w, f, spec, mask, near, window):
    x, y, d = parts(spec, w)
    h, k = mask.shape
    valid = (x >= 0) & (x < k) & (y >= 0) & (y < h)
    x = x.clip(0, k - 1)
    y = y.clip(0, h - 1)
    wallhit = valid & mask[y, x]
    broad = valid & near[y, x]
    pos = w[f]
    nn = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    align = abs(nn[:, :2] @ spec["normal"]) > 0.65 * np.linalg.norm(nn, axis=1)
    hits = wallhit[f].sum(1)
    # A supported cell wins over a nearby, differently slanted copy in the old mesh.
    remove = align & (hits >= 2) & (abs(d[f]).max(1) < 0.25)
    r = abs(d) < 0.15
    candidate = align & (broad[f].sum(1) >= 2) & r[f].all(1) & ~remove
    ids = np.unique(f[candidate])
    ids = ids[broad[ids]]
    old = d[ids].copy()
    w[ids, :2] -= d[ids, None] * np.array(spec["normal"])
    if window is not None:
        c, poly = window
        from common import project

        uv, z = project(c, w)
        ix, iy = np.floor(np.clip(uv, -1e5, 1e5)).astype("i4").T
        glazing = (
            (z > 0)
            & (ix >= 0)
            & (iy >= 0)
            & (ix < 960)
            & (iy < 720)
            & (poly[iy.clip(0, 719), ix.clip(0, 959)] > 0)
        )
        remove |= glazing[f].all(1) & (d[f].min(1) > 0.075) & (d[f].max(1) < 0.5)
    return w, f[~remove], old, int(remove.sum())


def pack(method, stage="walkway", area=AREA, source=None):
    spec = json.loads((DEST / (stage + "_survey.json")).read_text())
    scene = Scene(stage)
    doc, blob = read(source or DEST / f"house_{method}_SGBM_walls.glb")
    scene.doc = doc
    scene.payload = bytearray(blob)
    del blob
    survey = Survey()
    n0 = 93
    cam = survey.camera(n0)
    addcams = (
        json.loads((area / "pose_rows.json").read_text())
        if (area / "pose_rows.json").exists()
        else {}
    )
    from common import calibration

    if str(n0) in addcams:
        cam = calibration(addcams[str(n0)])
    window = None
    if spec["window_parts"]:
        from walkway import raw

        poly = np.zeros((720, 960), "u1")
        cv.fillPoly(
            poly, [raw(93, [(1, 54), (56, 43), (56, 136), (1, 139)]).astype("i4")], 1
        )
        window = (cam, poly)
    with np.load(area / "wall.npz") as data:
        mask = data["valid"]
        texture = data["tex"]
    near = cv.dilate(mask.astype("u1"), np.ones((7, 7), "u1")) > 0
    original = doc["meshes"][0]["primitives"]
    doc["meshes"][0]["primitives"] = []
    removal = 0
    errors = []
    clipped = 0
    walls = dict(WALLS, west_side=spec)
    auto = {
        s["name"]: s["labels"][0]
        for s in json.loads((DEST / "planes.json").read_text())
    }
    for p in original:
        label = doc["materials"][p["material"]]["name"]
        if label == "Wall / west_side":
            continue
        region = label.split(" / SGBM")[0]
        if label.startswith("Wall / "):
            region = auto[label.removeprefix("Wall / ")]
        if label.startswith("mirror_"):
            region = label.removeprefix("mirror_")
        idx = p["attributes"]["POSITION"]
        w = array(scene, idx) @ ZUP
        f = array(scene, p["indices"]).reshape(-1, 3)
        if region in EXTERIOR and (abs(w[:, 0] + 8.05) < 0.5).any():
            w, f, e, rm = clean(w, f, spec, mask, near, window)
            errors.extend(e.tolist())
            removal += rm
            if len(e):
                v = (w @ ZUP.T).astype("<f4")
                a = doc["accessors"][idx]
                pos = doc["bufferViews"][a["bufferView"]]["byteOffset"]
                scene.payload[pos : pos + v.nbytes] = v.tobytes()
                a.update(min=v.min(0).tolist(), max=v.max(0).tolist())
        elif region in ROOMS and region not in EXTERIOR:
            a, b = outside(w, f, walls)
            clipped += int((a | b).sum())
            f = f[~(a | b)]
        if not len(f):
            continue
        if len(f) * 3 != doc["accessors"][p["indices"]]["count"]:
            p["indices"] = scene.array(f.ravel(), "<u4", "SCALAR", 5125)
        doc["meshes"][0]["primitives"].append(p)
    eye = np.array([-12, 3, 1.3])
    grid_faces = grid_mesh(
        scene,
        "Walkway / measured stucco",
        grid(spec, spec["pitch"]),
        mask,
        texture,
        eye,
    )
    with np.load(area / "detail.npz") as a:
        w, f, e, _ = clean(a["w"].copy(), a["f"], spec, mask, near, window)
        ix, inv = np.unique(f, return_inverse=True)
        scene.add(
            "Walkway / foundation and details",
            w[ix],
            inv.reshape(-1, 3),
            a["uv"][ix],
            a["atlas"].tobytes(),
            a["rgb"][ix],
        )
    for key in spec["window_parts"]:
        with np.load(area / (key + ".npz")) as a:
            grid_mesh(scene, key, a["w"], a["ok"], a["tex"], a["eye"])
            if "glass" in key:
                mat = doc["materials"][-1]
                mat.pop("extensions", None)
                mat["pbrMetallicRoughness"].update(
                    roughnessFactor=0.14, metallicFactor=0.15
                )
                mat["emissiveTexture"] = dict(
                    mat["pbrMetallicRoughness"]["baseColorTexture"]
                )
                mat["emissiveFactor"] = [0.5] * 3
    for n in (84, 91, 97):
        c = survey.camera(n)
        if str(n) in addcams:
            c = calibration(addcams[str(n)])
        camera(
            doc,
            f"Дорожка · кадр {n}",
            dict(center=c["C"], basis=c["B"], K=c["K"], size=[960, 720]),
        )
    doc["nodes"][0]["name"] = "Дом · стена вдоль дорожки · " + method
    doc["extras"]["walkway"] = spec
    scene.write(DEST / f"house_{method}_SGBM_{stage}.glb")
    return dict(
        method=method,
        replaced_faces=removal,
        projected_vertices=len(errors),
        changed_footprint_faces=clipped,
        walkway_triangles=grid_faces,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        stats = list(pool.map(pack, METHODS))
    (DEST / "walkway_pack.json").write_text(json.dumps(stats, indent=2))

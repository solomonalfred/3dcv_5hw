"""Put every legacy walkway observation and camera in the measured, common street-camera frame."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import multiprocessing as mp
import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
from common import DEST, OUT, CACHE_ROOT, ZUP, ROOMS, RECIPE, Scene, read, calibration
from build import CACHE, holdouts
from package import camera, upright
from west_survey import Survey, TEST
from track_refine import NEW
from guided_walkway import Refined
from pack_walkway import clean
from pack_house import grid_mesh
from wall_consensus import fuse, grid
from sweep import METHODS


def similarity(survey):
    rs = ROOMS["Side wall"]
    train = [r for r in rs if r["n"] not in TEST]
    a = np.stack([r["center"] for r in train])
    b = np.stack([survey.camera(r["n"])["C"] for r in train])
    r = (
        Rotation.from_matrix(
            [survey.camera(q["n"])["B"] @ np.array(q["basis"]).T for q in train]
        )
        .mean()
        .as_matrix()
    )
    x = a @ r.T
    scale = np.sum((x - x.mean(0)) * (b - b.mean(0))) / np.square(x - x.mean(0)).sum()
    t = b.mean(0) - x.mean(0) * scale
    withheld = [row for row in rs if row["n"] in TEST]
    errors = [
        np.linalg.norm(
            scale * np.array(row["center"]) @ r.T + t - survey.camera(row["n"])["C"]
        )
        for row in withheld
    ]
    return dict(
        rotation=r.tolist(),
        scale=float(scale),
        translation=t.tolist(),
        group_rotation_deg=float(np.rad2deg(Rotation.from_matrix(r).magnitude())),
        side_normal_tilt_before_deg=float(abs(np.rad2deg(np.arcsin(r[0, 2])))),
        held_camera_centers_m=errors,
    )


def frontpanel(s):
    specs = json.loads((DEST / "planes.json").read_text())
    spec = next(x for x in specs if x["name"] == "west_front")
    meta = json.loads((NEW / "native.json").read_text())
    views = []
    for i, rec in enumerate(meta["per_view"]):
        n = int(rec["name"][6:11])
        c = s.camera(n)
        c["d"] = np.load(NEW / f"depth_{i:06}.npy", mmap_mode="r")
        c["scale"] = 1.0
        views.append(c)
    valid, tex = fuse(spec, views)
    np.savez_compressed(NEW / "front_correct.npz", tex=tex, valid=valid)
    return spec


def final(method):
    cv.setNumThreads(1)
    print("Registering", method, flush=True)
    survey = Refined()
    measure = json.loads((DEST / "walkway_registration.json").read_text())
    reg = measure["transform"]
    r = np.asarray(reg["rotation"])
    scale = reg["scale"]
    offset = np.array(reg["translation"])

    # The sparse correspondence transform is applied before any metric wall filtering.
    def place(w):
        return scale * w @ r.T + offset

    spec = json.loads((DEST / "guided_survey.json").read_text())
    with np.load(NEW / "wall.npz") as s:
        mask = s["valid"]
        texture = s["tex"]
    near = cv.dilate(mask.astype("u1"), np.ones((7, 7), "u1")) > 0
    front = measure["front"]
    with np.load(NEW / "front_correct.npz") as s:
        fm = s["valid"]
        ft = s["tex"]
    from pack_house import sample_support
    from walkway import raw

    c93 = survey.camera(93)
    glassmask = np.zeros((720, 960), "u1")
    cv.fillPoly(
        glassmask, [raw(93, [(1, 54), (56, 43), (56, 136), (1, 139)]).astype("i4")], 1
    )
    window = (c93, glassmask)
    src = DEST / f"house_{method}_SGBM_walkway.glb"
    doc, blob = read(src)
    scene = Scene("Registered exterior")
    scene.doc = doc
    scene.payload = bytearray(blob)
    del blob
    original = doc["meshes"][0]["primitives"]
    keep = []
    for p in original:
        name = doc["materials"][p["material"]]["name"]
        if (
            name == "Side wall"
            or name.startswith(("Side wall /", "Walkway /", "walkway_"))
            or name in ("Wall / west_front", "Фасад · west_front", "Wall / west_side")
        ):
            continue
        keep.append(p)
    doc["meshes"][0]["primitives"] = keep

    def exterior(label, w, f, uv, atlas, rgb=None, jpg=False):
        w, f, _, _ = clean(w.copy(), f, spec, mask, near, window)
        hit, err = sample_support(front, fm, w)
        tri = w[f]
        nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        aligned = abs(nn[:, :2] @ front["normal"]) > 0.65 * np.linalg.norm(nn, axis=1)
        f = f[~(aligned & (hit[f].sum(1) >= 2) & (abs(err[f]).max(1) < 0.16))]
        if not len(f):
            return
        used, inv = np.unique(f, return_inverse=True)
        scene.add(
            label,
            w[used],
            inv.reshape(-1, 3),
            uv[used],
            atlas,
            rgb[used] if rgb is not None else None,
        )
        if jpg:
            doc["images"][-1]["mimeType"] = "image/jpeg"

    rec = RECIPE["Side wall"]
    folder = "dense" + ("_" + rec["variant"] if rec["variant"] != "base" else "")
    with np.load(CACHE / folder / rec["method"] / "Side wall" / "mesh.npz") as d:
        exterior(
            "Side wall",
            place(d["world"]),
            d["faces"],
            d["uv"],
            d["atlas"].tobytes(),
            d["rgb"],
        )
    root = CACHE_ROOT / "detail_mesh" / method / "Side wall"
    from common import image

    for n in json.loads((root / "frames.json").read_text()):
        with np.load(root / f"{n}.npz") as d:
            pix = d["uv"] * [960, 720]
            lo = np.maximum(0, pix.min(0).astype(int) - 3)
            hi = np.minimum([960, 720], np.ceil(pix.max(0)).astype(int) + 3)
            if (hi <= lo).any():
                continue
            _, jpg = cv.imencode(
                ".jpg",
                image(n)[lo[1] : hi[1], lo[0] : hi[0]],
                [cv.IMWRITE_JPEG_QUALITY, 90],
            )
            exterior(
                f"Side wall / SGBM {n}",
                place(d["w"]),
                d["faces"],
                (pix - lo) / (hi - lo),
                jpg.tobytes(),
                jpg=True,
            )
    grid_mesh(
        scene,
        "Walkway / measured stucco",
        grid(spec, spec["pitch"]),
        mask,
        texture,
        np.array([-12, 3, 1.3]),
    )
    with np.load(NEW / "detail.npz") as d:
        exterior(
            "Walkway / foundation and details",
            d["w"],
            d["f"],
            d["uv"],
            d["atlas"].tobytes(),
            d["rgb"],
        )
    for k in spec["window_parts"]:
        with np.load(NEW / (k + ".npz")) as d:
            grid_mesh(scene, k, d["w"], d["ok"], d["tex"], d["eye"])
        if "glass" in k:
            mat = doc["materials"][-1]
            mat.pop("extensions", None)
            pbr = mat["pbrMetallicRoughness"]
            pbr.update(roughnessFactor=0.14, metallicFactor=0.15)
            mat["emissiveTexture"] = dict(pbr["baseColorTexture"])
            mat["emissiveFactor"] = [0.5] * 3
    grid_mesh(scene, "Wall / west_front", grid(front), fm, ft, np.array([-6, -5, 1.5]))
    for node in doc["nodes"]:
        if node.get("name") == "Side wall" and "camera" in node:
            v = survey.camera(holdouts(ROOMS)["Side wall"])
            b, _, _, _ = upright(dict(basis=v["B"], K=v["K"], size=[960, 720]))
            m = np.eye(4)
            m[:3, :3] = ZUP @ b * np.array([1, -1, -1])
            m[:3, 3] = ZUP @ v["C"]
            node["matrix"] = m.T.ravel().tolist()
    doc["nodes"][0]["name"] = "Дом · " + method + " · привязка к общей системе камер"
    doc["extras"].update(walkway=spec, side_frame_correction=reg)
    # Remove unreferenced buffers from superseded photographed patches and old poses.
    compact(scene)
    scene.write(DEST / f"house_{method}_COLMAP_walkway_v3.glb")
    print("Registered house", method, flush=True)


def compact(scene):
    d = scene.doc
    prims = d["meshes"][0]["primitives"]

    def reindex(kind, ids):
        ids = sorted(set(ids))
        lookup = {o: n for n, o in enumerate(ids)}
        d[kind] = [d[kind][i] for i in ids]
        return lookup

    mats = reindex("materials", (p["material"] for p in prims))
    for p in prims:
        p["material"] = mats[p["material"]]
    refs = []
    for m in d["materials"]:
        p = m["pbrMetallicRoughness"]
        if "baseColorTexture" in p:
            refs.append(p["baseColorTexture"])
        if "emissiveTexture" in m:
            refs.append(m["emissiveTexture"])
    tex = reindex("textures", (a["index"] for a in refs))
    for a in refs:
        a["index"] = tex[a["index"]]
    im = reindex("images", (a["source"] for a in d["textures"]))
    for a in d["textures"]:
        a["source"] = im[a["source"]]
    ix = reindex(
        "accessors",
        [i for p in prims for i in [*p["attributes"].values(), p["indices"]]],
    )
    for p in prims:
        p["attributes"] = {k: ix[i] for k, i in p["attributes"].items()}
        p["indices"] = ix[p["indices"]]
    blocks = d["accessors"] + d["images"]
    bi = reindex("bufferViews", (b["bufferView"] for b in blocks))
    for b in blocks:
        b["bufferView"] = bi[b["bufferView"]]
    payload = bytearray()
    for v in d["bufferViews"]:
        start = v["byteOffset"]
        length = v["byteLength"]
        v["byteOffset"] = len(payload)
        payload.extend(memoryview(scene.payload)[start : start + length])
        payload.extend(bytes(-len(payload) % 4))
    scene.payload = payload


if __name__ == "__main__":
    cv.setNumThreads(1)
    s = Refined()
    reg = similarity(Survey())
    front = frontpanel(s)
    (DEST / "walkway_registration.json").write_text(
        json.dumps(dict(transform=reg, front=front), indent=2)
    )
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(final, METHODS))

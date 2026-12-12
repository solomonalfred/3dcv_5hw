"""Triangulate closed three-camera tracks in the surveyed coordinate system."""

import json
import os
import struct
import sys
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from match import CACHE, HERE, NPOINTS, photo, plan, triples

sys.path[:0] = [str(HERE.parent), str(HERE.parent / "colmap_rebuild")]
from package import ZUP, sample
from room_bounds import clip
from reconstruct import save as save_cloud

OUT = Path(os.getenv("HOUSE_OUTPUT", HERE))
CONTROLS = json.loads((HERE / "controls.json").read_text())
SIZE = np.array([960, 720])


def calibration(row):
    f, x, y, k = row["params"]
    B = np.array(row["basis"])
    cen = np.array(row["center"])
    K = np.array([[f, 0.0, x], [0.0, f, y], [0.0, 0.0, 1.0]])
    D = np.array([k, 0.0, 0.0, 0.0])
    return dict(
        n=row["n"],
        B=B,
        C=cen,
        P=np.column_stack([B.T, -B.T @ cen]),
        K=K,
        D=D,
        mirror=np.array(row["mirror"], "f4"),
    )


def project(cam, world):
    local = (world - cam["C"]) @ cam["B"]
    z = local[:, 2]
    p = local[:, :2] / np.where(abs(z) > 1e-8, z, 1e-8)[:, None]
    p = p * (1 + cam["D"][0] * np.sum(p * p, axis=1, keepdims=True))
    return p * cam["K"][0, 0] + cam["K"][:2, 2], z


@lru_cache(12)
def points(method, n):
    with np.load(
        CACHE / (method if method in {"SIFT", "XFeat"} else "DaD") / f"{n}.npz"
    ) as f:
        return (f["k"][0].astype("f8") + 1) * SIZE / 2


@lru_cache(20)
def matches(method, a, b):
    with np.load(CACHE / ("match_" + method) / f"{a}_{b}.npz") as f:
        return f["m"]


@lru_cache(6)
def image(n):
    return photo(n)


def mirror_ok(cam, pts):
    if not len(cam["mirror"]):
        return np.ones(len(pts), bool)
    poly = cam["mirror"]
    return np.array([cv.pointPolygonTest(poly, tuple(p), True) < -4 for p in pts], bool)


def site_ok(label, world, cams, shapes):
    ids = clip(label, world, np.arange(len(world))[:, None]).ravel()
    valid = np.zeros(len(world), bool)
    valid[ids] = True
    if not shapes:
        return valid
    inside = np.zeros(len(world), int)
    outside = inside.copy()
    for n, polygon in shapes.items():
        if int(n) not in cams:
            continue
        uv, z = project(cams[int(n)], world)
        seen = (z > 0) & np.all((uv >= 0) & (uv < SIZE), axis=1)
        mask = np.zeros((720, 960), np.uint8)
        cv.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 1)
        wide = cv.dilate(mask, np.ones((25, 25), np.uint8))
        xy = np.clip(np.rint(uv), [0, 0], SIZE - 1).astype(int)
        x, y = xy.T
        inside += seen & (mask[y, x] > 0)
        outside += seen & (wide[y, x] == 0)
    return valid & (inside >= 1) & (outside == 0)


def triangulate(method, label, cams, ns, shapes):
    a, b, c = ns
    ab = matches(method, a, b)
    bc = dict(matches(method, b, c))
    ac = dict(matches(method, a, c))
    ijk = [(i, j, ac[i]) for i, j in ab if i in ac and bc.get(j) == ac[i]]
    if not ijk:
        return None
    ids = np.array(ijk)
    A, B, C = (cams[n] for n in ns)
    uv = [points(method, n)[ids[:, col]] for col, n in enumerate(ns)]
    q = [
        cv.undistortPoints(p[:, None], cam["K"], cam["D"]).reshape(-1, 2)
        for p, cam in zip(uv, (A, B, C))
    ]
    h = cv.triangulatePoints(A["P"], C["P"], q[0].T, q[2].T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        world = h[:, :3] / h[:, 3, None]
    world = np.nan_to_num(world, nan=1e6, posinf=1e6, neginf=-1e6).clip(-1e6, 1e6)
    predicted = [project(cam, world) for cam in (A, B, C)]
    err = np.array(
        [np.linalg.norm(p - obs, axis=1) for (p, _), obs in zip(predicted, uv)]
    )
    depths = np.array([z for _, z in predicted])
    ra = world - A["C"]
    rc = world - C["C"]
    cos = (ra * rc).sum(1) / np.maximum(
        1e-12, np.linalg.norm(ra, axis=1) * np.linalg.norm(rc, axis=1)
    )
    ok = (
        (depths.min(0) > 0.12)
        & (depths.max(0) < 50)
        & (cos < np.cos(np.deg2rad(1)))
        & (err[[0, 2]].max(0) <= 3)
    )
    for cam, p in zip((A, B, C), uv):
        ok &= mirror_ok(cam, p)
    test = err[1, ok]
    ok &= err[1] <= 3
    world, mid = world[ok], uv[1][ok]
    keep = site_ok(label, world, cams, shapes)
    return world[keep], mid[keep], test


def colors(n, uv):
    xy = np.clip(np.floor(uv), [0, 0], SIZE - 1).astype(int)
    return image(n)[xy[:, 1], xy[:, 0]].astype("f4")


def holdouts(rooms):
    return {
        label: sample({"label": label, "cameras": seq})["n"]
        for label, seq in rooms.items()
    }


def rgb_cloud(n, points2):
    return colors(n, points2)[:, ::-1].astype("u1")


class Scene:
    def __init__(self, method):
        self.payload = bytearray()
        self.doc = dict(
            asset=dict(version="2.0", generator="COLMAP survey and " + method),
            scene=0,
            scenes=[dict(nodes=[0])],
            nodes=[dict(mesh=0, name="Дом · " + method)],
            meshes=[dict(primitives=[])],
            bufferViews=[],
            accessors=[],
            images=[],
            textures=[],
            materials=[],
            cameras=[],
            extensionsUsed=["KHR_materials_unlit"],
        )

    def block(self, data):
        views = self.doc["bufferViews"]
        views.append(dict(buffer=0, byteOffset=len(self.payload), byteLength=len(data)))
        self.payload.extend(data)
        self.payload.extend(bytes(-len(self.payload) % 4))
        return len(views) - 1

    def array(self, arr, dtype, kind, component, **details):
        arr = np.ascontiguousarray(arr, dtype=dtype)
        acc = self.doc["accessors"]
        acc.append(
            dict(
                bufferView=self.block(arr.tobytes()),
                type=kind,
                componentType=component,
                count=len(arr),
                **details,
            )
        )
        return len(acc) - 1

    def add(self, label, xyz, faces, uv=None, atlas=None, rgb=None):
        xyz = np.asarray(xyz @ ZUP.T, dtype="f4")
        d = self.doc
        attrs = dict(
            POSITION=self.array(
                xyz,
                "<f4",
                "VEC3",
                5126,
                min=xyz.min(0).tolist(),
                max=xyz.max(0).tolist(),
            )
        )
        pbr = dict(metallicFactor=0, roughnessFactor=1.0)
        if uv is not None:
            d["images"].append(
                dict(name=label, bufferView=self.block(atlas), mimeType="image/png")
            )
            d["textures"].append(dict(source=len(d["images"]) - 1))
            pbr["baseColorTexture"] = dict(index=len(d["textures"]) - 1)
            attrs["TEXCOORD_0"] = self.array(uv, "<f4", "VEC2", 5126)
            rgba = np.full((len(xyz), 4), 65535, "<u2")
            if rgb is not None:
                s = rgb.astype("f4") / 255
                rgba[:, :3] = np.rint(
                    np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
                    * 65535
                )
            attrs["COLOR_0"] = self.array(rgba, "<u2", "VEC4", 5123, normalized=True)
        else:
            pbr.update(
                baseColorFactor=[0.55, 0.55, 0.55, 1],
                metallicFactor=1.0,
                roughnessFactor=0.05,
            )
        mat = dict(name=label, doubleSided=True, pbrMetallicRoughness=pbr)
        if uv is not None:
            mat["extensions"] = {"KHR_materials_unlit": {}}
        d["materials"].append(mat)
        d["meshes"][0]["primitives"].append(
            dict(
                attributes=attrs,
                indices=self.array(faces.ravel(), "<u4", "SCALAR", 5125),
                material=len(d["materials"]) - 1,
            )
        )

    def write(self, path):
        self.doc["buffers"] = [dict(byteLength=len(self.payload))]
        desc = json.dumps(self.doc, separators=(",", ":"), ensure_ascii=False).encode()
        desc += b" " * (-len(desc) % 4)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as file:
            file.write(
                struct.pack("<4sII", b"glTF", 2, 28 + len(desc) + len(self.payload))
            )
            file.write(struct.pack("<I4s", len(desc), b"JSON") + desc)
            file.write(struct.pack("<I4s", len(self.payload), b"BIN\0"))
            file.write(self.payload)
        tmp.replace(path)


def build(method):
    from fcntl import flock, LOCK_EX

    locks = CACHE / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    tag = "LoMa_B128" if method == "LoMa" else method
    with (locks / ("sparse_" + method + ".lock")).open("a") as lock:
        flock(lock, LOCK_EX)
        metrics = OUT / f"metrics_{method}.json"
        if (
            metrics.exists()
            and (OUT / f"points_{tag}.ply").is_file()
            and json.loads(metrics.read_text()).get("keypoint_budget") == NPOINTS
        ):
            return
        _build(method)


def _build(method):
    rooms = plan()
    held = holdouts(rooms)
    excluded = set(held.values())
    clouds = []
    stats = {}
    errors = []
    for label, seq in rooms.items():
        cams = {r["n"]: calibration(r) for r in seq}
        shapes = {
            int(n): np.asarray(s, "f4")
            for n, s in CONTROLS["silhouettes"].get(label, {}).items()
            if int(n) in cams
        }
        tests = []
        coverage = []
        total = 0
        tracks = 0
        for ns in triples(seq):
            if excluded.intersection(ns):
                continue
            total += 1
            result = triangulate(method, label, cams, ns, shapes)
            if result is None:
                coverage.append(0)
                continue
            world, pix, test = result
            tests.extend(test)
            tracks += len(world)
            cells = np.floor(pix / np.array([60, 60])).astype(int)
            coverage.append(len(np.unique(cells, axis=0)) / 192)
            if not len(world):
                continue
            n = ns[1]
            clouds.append((world, rgb_cloud(n, pix)))
        errors.extend(tests)
        stats[label] = dict(
            triples=total,
            validated=tracks,
            grid=float(np.mean(coverage)) if total else 0,
            third_error=float(np.median(tests)) if len(tests) else None,
            held_frame=held[label],
        )
    OUT.mkdir(exist_ok=True, parents=True)
    tag = "LoMa_B128" if method == "LoMa" else method
    tmp = OUT / f"points_{tag}.partial"
    save_cloud(tmp, clouds, 0.015)
    tmp.replace(OUT / f"points_{tag}.ply")
    counts = [
        len(points(method, n))
        for n in sorted({c["n"] for seq in rooms.values() for c in seq})
    ]
    backends = {}
    for pair in (CACHE / ("match_" + method)).glob("*.npz"):
        with np.load(pair) as f:
            backend = str(f["device"]) if "device" in f else "cpu"
        backends[backend] = backends.get(backend, 0) + 1
    summary = dict(
        method=method,
        keypoint_budget=NPOINTS,
        matched_pairs_by_device=backends,
        actual_keypoints=dict(
            min=min(counts),
            median=float(np.median(counts)),
            max=max(counts),
            total=sum(counts),
        ),
        rooms=stats,
        grid=float(np.median([r["grid"] for r in stats.values()])),
        validated=sum(r["validated"] for r in stats.values()),
        third_error=float(np.median(errors)),
        tested=len(errors),
        mirrors=len(CONTROLS["mirrors"]),
    )
    (OUT / f"metrics_{method}.json").write_text(json.dumps(summary, indent=2))
    print(method, {k: v for k, v in summary.items() if k != "rooms"}, flush=True)


if __name__ == "__main__":
    for method in sys.argv[1:]:
        build(method)

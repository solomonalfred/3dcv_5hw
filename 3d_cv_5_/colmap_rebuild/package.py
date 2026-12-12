"""Combine registered TSDF surfaces, embed camera poses, and render the exported GLB."""

from pathlib import Path
import json, struct, os, sys, ctypes
from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
work = Path(os.environ.get("HOUSE_COLMAP_WORK", "/tmp/full_house_colmap"))
sys.path.insert(0, str(here.parent))
from preview import raster

ZUP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
names = {
    "Front return": "Вход со двора",
    "Bathroom window": "Ванная, окно",
    "Bay windows": "Эркер",
    "Porch": "Крыльцо",
    "Entrance": "Вход",
    "Side wall": "Боковая стена",
    "Courtyard passage": "Дворовый проход",
    "Courtyard facade": "Дворовый фасад",
    "Hall": "Холл",
    "Sitting room": "Гостиная",
    "Living room": "Большая гостиная",
    "Kitchen": "Кухня",
    "Dining area": "Столовая",
    "Lower stairs": "Лестница",
    "Upper stairs": "Верхний марш",
    "Landing": "Площадка",
    "Study": "Кабинет",
    "Green bedroom": "Зелёная спальня",
    "Peach bedroom": "Персиковая спальня",
    "Bathroom entrance": "Дверь ванной",
    "Bathroom": "Ванная",
}


def read(path):
    with path.open("rb") as f:
        assert struct.unpack("<4sII", f.read(12)) == (b"glTF", 2, path.stat().st_size)
        n, _ = struct.unpack("<I4s", f.read(8))
        d = json.loads(f.read(n))
        n, _ = struct.unpack("<I4s", f.read(8))
        b = f.read(n)
        assert len(b) == n
    return d, b


preferred = {
    "Entrance": 19,
    "Side wall": 76,
    "Bay windows": 157,
    "Hall": 306,
    "Living room": 386,
    "Kitchen": 497,
    "Bathroom": 955,
    "Bathroom window": 938,
    "Green bedroom": 838,
    "Landing": 698,
    "Peach bedroom": 876,
    "Study": 726,
}


def sample(meta):
    cams = meta["cameras"]
    n = preferred.get(meta["label"], cams[len(cams) // 2]["n"])
    return min(cams, key=lambda c: abs(c["n"] - n))


def upright(c):
    basis = np.array(c["basis"])
    forward = basis[:, 2]
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    w, h = c["size"]
    if abs(basis[2, 0]) > abs(basis[2, 1]):
        w, h = h, w
    K = np.array([[c["K"][0][0], 0, w / 2], [0, c["K"][1][1], h / 2], [0, 0, 1.0]])
    return np.column_stack([right, down, forward]), K, w, h


def camera(doc, label, c):
    basis, K, w, h = upright(c)
    orient = basis * np.array([1, -1, -1])
    assert np.linalg.det(orient) > 0.99
    matrix = np.eye(4)
    matrix[:3, :3] = ZUP @ orient
    matrix[:3, 3] = ZUP @ c["center"]
    doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
    doc["nodes"].append(
        dict(name=label, camera=len(doc["cameras"]), matrix=matrix.T.ravel().tolist())
    )
    doc["cameras"].append(
        dict(
            name=label,
            type="perspective",
            perspective=dict(
                aspectRatio=w / h,
                yfov=2 * np.arctan(h / (2 * c["K"][0][0])),
                znear=0.03,
            ),
        )
    )


def align_room(meta, d, b):
    from room_bounds import adjust, clip

    R, t, s = adjust(meta, work)
    label = meta["label"]
    for c in meta["cameras"]:
        c["center"] = (s * R @ c["center"] + t).tolist()
        c["basis"] = (R @ c["basis"]).tolist()
    prim = d["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    blocks = []
    for view in d["bufferViews"]:
        start = view.get("byteOffset", 0)
        blocks.append(b[start : start + view["byteLength"]])

    def array(key):
        a = d["accessors"][key]
        return np.frombuffer(
            blocks[a["bufferView"]],
            {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]],
        ).reshape(a["count"], -1)

    def replace(key, values):
        a = d["accessors"][key]
        arr = values.astype(array(key).dtype)
        blocks[a["bufferView"]] = arr.tobytes()
        a["count"] = len(arr)
        if "min" in a:
            a.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())

    xyz = array(attrs["POSITION"]) @ ZUP
    world = s * xyz @ R.T + t
    faces = clip(label, world, array(prim["indices"]).reshape(-1, 3))
    ids, inv = np.unique(faces, return_inverse=True)
    for name, key in attrs.items():
        if name == "POSITION":
            v = world[ids] @ ZUP.T
        elif name == "NORMAL":
            v = array(key)[ids] @ ZUP @ R.T @ ZUP.T
        else:
            v = array(key)[ids]
        replace(key, v)
    replace(prim["indices"], inv.reshape(-1, 1))
    meta["triangles"] = len(faces)
    meta["room_scale_adjustment"] = float(s)
    blob = bytearray()
    for view, block in zip(d["bufferViews"], blocks):
        view.update(byteOffset=len(blob), byteLength=len(block))
        blob.extend(block)
        blob.extend(bytes(-len(blob) % 4))
    return blob


def combine():
    doc = dict(
        asset=dict(version="2.0", generator="COLMAP / multiview SGBM / TSDF"),
        scene=0,
        scenes=[{"nodes": [0]}],
        nodes=[{"mesh": 0, "name": "Дом"}],
        meshes=[{"primitives": []}],
        extensionsUsed=["KHR_materials_unlit"],
        bufferViews=[],
        accessors=[],
        images=[],
        samplers=[],
        textures=[],
        materials=[],
        cameras=[],
    )
    blob = bytearray()
    summary = []
    for f in sorted((work / "dense").glob("*/result.json")):
        meta = json.loads(f.read_text())
        label = meta["label"]
        d, b = read(f.parent / "surface.glb")
        b = align_room(meta, d, b)
        nv, na, im, sm, tx, mt = (
            len(doc[k])
            for k in (
                "bufferViews",
                "accessors",
                "images",
                "samplers",
                "textures",
                "materials",
            )
        )
        for v in d["bufferViews"]:
            v["byteOffset"] = v.get("byteOffset", 0) + len(blob)
        for a in d["accessors"]:
            a["bufferView"] += nv
        for image in d["images"]:
            image["bufferView"] += nv
            image["name"] = label
        for tex in d["textures"]:
            tex["source"] += im
            tex["sampler"] += sm
        for m in d["materials"]:
            m["name"] = label
            m["doubleSided"] = False
            m["extensions"] = {"KHR_materials_unlit": {}}
            m["pbrMetallicRoughness"]["baseColorTexture"]["index"] += tx
        for k in (
            "bufferViews",
            "accessors",
            "images",
            "samplers",
            "textures",
            "materials",
        ):
            doc[k].extend(d[k])
        for p in d["meshes"][0]["primitives"]:
            p["indices"] += na
            p["material"] += mt
            p["attributes"] = {k: x + na for k, x in p["attributes"].items()}
            doc["meshes"][0]["primitives"].append(p)
        blob.extend(b)
        blob.extend(bytes(-len(blob) % 4))
        c = sample(meta)
        camera(doc, f"{names[label]} · {c['n']:05d}", c)
        summary.append(meta)
    from mirror_frames import measured

    mirrors, errors = measured(work)
    if mirrors:
        vertices = np.vstack(mirrors) @ ZUP.T
        indices = np.vstack(
            [np.array([[0, 1, 2], [0, 2, 3]]) + 4 * i for i in range(len(mirrors))]
        )

        def accessor(array, kind, component):
            v = len(doc["bufferViews"])
            doc["bufferViews"].append(
                dict(buffer=0, byteOffset=len(blob), byteLength=array.nbytes)
            )
            blob.extend(array.tobytes())
            blob.extend(bytes(-len(blob) % 4))
            a = dict(bufferView=v, componentType=component, count=len(array), type=kind)
            if kind == "VEC3":
                a.update(min=array.min(0).tolist(), max=array.max(0).tolist())
            doc["accessors"].append(a)
            return len(doc["accessors"]) - 1

        pos = accessor(vertices.astype("<f4"), "VEC3", 5126)
        faces = accessor(indices.astype("<u4").ravel(), "SCALAR", 5125)
        mat = len(doc["materials"])
        doc["materials"].append(
            dict(
                name="Измеренные зеркала",
                doubleSided=True,
                pbrMetallicRoughness=dict(
                    baseColorFactor=[0.55, 0.55, 0.55, 1],
                    metallicFactor=1,
                    roughnessFactor=0.05,
                ),
            )
        )
        doc["meshes"][0]["primitives"].append(
            dict(attributes=dict(POSITION=pos), indices=faces, material=mat)
        )
        doc["extras"] = dict(mirror_check_px=errors)
    print("MIRRORS", len(mirrors), errors)
    assert summary
    doc["buffers"] = [dict(byteLength=len(blob))]
    j = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    path = here / "house.glb"
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        f.write(
            struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(blob))
            + struct.pack("<I4s", len(j), b"JSON")
            + j
            + struct.pack("<I4s", len(blob), b"BIN\0")
            + blob
        )
    tmp.replace(path)
    return path, summary


def unpack(path):
    d, b = read(path)

    def block(k):
        v = d["bufferViews"][k]
        start = v.get("byteOffset", 0)
        return memoryview(b)[start : start + v["byteLength"]]

    def arr(k):
        a = d["accessors"][k]
        return np.frombuffer(
            block(a["bufferView"]),
            {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]],
        ).reshape(a["count"], -1)

    result = []
    for p in d["meshes"][0]["primitives"]:
        attrs = p["attributes"]
        xyz = arr(attrs["POSITION"])
        faces = arr(p["indices"]).reshape(-1, 3).astype("u4")
        assert np.isfinite(xyz).all() and len(faces) and faces.max() < len(xyz)
        if "TEXCOORD_0" not in attrs:
            result.append(
                (
                    xyz,
                    np.zeros((len(xyz), 2), "f4"),
                    np.full((len(xyz), 3), 0.55, "f4"),
                    np.empty((0, 0, 3), "u1"),
                    np.empty((0, 3), "u4"),
                    faces,
                )
            )
            continue
        uv = np.ascontiguousarray(arr(attrs["TEXCOORD_0"]))
        color = np.ascontiguousarray(arr(attrs["COLOR_0"])[:, :3].astype("f4") / 65535)
        idx = d["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorTexture"][
            "index"
        ]
        image = d["images"][d["textures"][idx]["source"]]
        tex = np.array(Image.open(BytesIO(block(image["bufferView"]))).convert("RGB"))
        textured = (color[faces] == 1).all(axis=(1, 2))
        result.append((xyz, uv, color, tex, faces[textured], faces[~textured]))
    return result


def render(geometry, center, basis, K, w, h, *, return_depth=False):
    rgb = np.full((h, w, 3), [228, 233, 235], dtype="u1")
    zbuf = np.full((h, w), np.inf, "f4")
    for xyz, uv, col, tex, ft, fc in geometry:
        cam = (xyz - center) @ basis
        z = cam[:, 2]
        uvw = cam @ K.T
        px = uvw[:, :2] / np.maximum(0.001, z[:, None])
        screen = np.ascontiguousarray(
            np.column_stack([np.clip(px, -1e5, 1e5), z]), "f4"
        )
        for attr, t, faces in [(uv, tex, ft), (col, np.empty((0, 0, 3), "u1"), fc)]:
            if len(faces):
                raster()(
                    screen.ctypes.data,
                    faces.ctypes.data,
                    len(faces),
                    attr.ctypes.data,
                    t.ctypes.data,
                    t.shape[1],
                    t.shape[0],
                    rgb.ctypes.data,
                    zbuf.ctypes.data,
                    w,
                    h,
                    int(len(tex) > 0),
                )
    if return_depth:
        return Image.fromarray(rgb), zbuf
    return Image.fromarray(rgb), float(np.isfinite(zbuf).mean())


def previews(path, summary):
    geom = unpack(path)
    target = ZUP @ np.array([0, 5, 2.4])
    center = ZUP @ np.array([-18, 22, 14])
    forward = target - center
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    basis = np.column_stack([right, down, forward])
    sample_xyz = np.vstack([g[0][:: max(1, len(g[0]) // 4000)] for g in geom])
    q = (sample_xyz - center) @ basis
    nd = q[:, :2] / q[:, 2:]
    lo, hi = np.quantile(nd, [0.0003, 0.9997], axis=0)
    focal = min(1030 / (hi[0] - lo[0]), 750 / (hi[1] - lo[1]))
    cx, cy = np.array([560, 420]) - focal * (lo + hi) / 2
    image, _ = render(
        geom,
        center,
        basis,
        np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]]),
        1120,
        840,
    )
    image.save(here / "overview.jpg", quality=94)
    import cv2 as cv

    ranked = [
        "Entrance",
        "Side wall",
        "Bay windows",
        "Hall",
        "Living room",
        "Kitchen",
        "Green bedroom",
        "Bathroom window",
    ]
    by = {m["label"]: m for m in summary}
    labels = [l for l in ranked if l in by]
    sheet = Image.new("RGB", (4 * 270, ((len(labels) + 3) // 4) * 334), "white")
    compare = Image.new("RGB", (4 * 270, ((len(labels) + 3) // 4) * 534), "white")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    for j, label in enumerate(labels):
        meta = by[label]
        c = sample(meta)
        basis, K, w, h = upright(c)
        im, frac = render(geom, ZUP @ c["center"], ZUP @ basis, K, w, h)
        idx = meta["cameras"].index(c)
        source = np.load(work / "dense" / label / "frames" / f"{idx:06d}.npy")
        H = K @ basis.T @ np.array(c["basis"]) @ np.linalg.inv(c["K"])
        ref = Image.fromarray(
            cv.warpPerspective(source, H, (w, h), borderValue=(230, 230, 230))[
                :, :, ::-1
            ]
        )
        x = j % 4 * 270
        y = j // 4 * 334
        yc = j // 4 * 534
        draw = ImageDraw.Draw(compare)
        draw.text(
            (x + 4, yc + 3),
            names[label] + " · " + str(c["n"]),
            font=font,
            fill="#17252b",
        )
        for row, (img, tag) in enumerate([(ref, "Фото"), (im.copy(), "Модель")]):
            img.thumbnail((264, 226))
            yy = yc + 25 + row * 250
            draw.text((x + 4, yy), tag, font=font, fill="#394952")
            compare.paste(img, (x + (270 - img.width) // 2, yy + 19))
        im.thumbnail((264, 300))
        sheet.paste(im, (x + (270 - im.width) // 2, y + 26))
        ImageDraw.Draw(sheet).text(
            (x + 4, y + 3), names[label], font=font, fill="#17252b"
        )
        print("RENDER", label, round(frac, 3))
    sheet.save(here / "views.jpg", quality=94)
    compare.save(here / "photos_and_mesh.jpg", quality=94)


if __name__ == "__main__":
    path, stats = combine()
    previews(path, stats)
    out = [{k: v for k, v in m.items() if k != "cameras"} for m in stats]
    (here / "verification.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False)
    )

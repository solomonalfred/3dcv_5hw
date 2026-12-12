"""Export observed RGB-D triangles with calibrated photographic UV textures."""

import json
import struct
import numpy as np


def patches(xyz, colors, valid, depth):
    # Triangles span neighboring samples only. Reject steep depth jumps.
    pos, rgb, ok, z = [v[::3, ::3] for v in (xyz, colors, valid, depth)]
    ids = np.arange(ok.size).reshape(ok.shape)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    tri = np.concatenate(
        [np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)]
    )
    tri = tri[ok.ravel()[tri].all(axis=1)]
    zs = z.ravel()[tri]
    tri = tri[np.ptp(zs, axis=1) < 0.08 * zs.min(axis=1)]
    vertices, inv = np.unique(tri, return_inverse=True)
    return (
        pos.reshape(-1, 3)[vertices],
        rgb.reshape(-1, 3)[vertices],
        inv.reshape(-1, 3),
    )


def glb(path, chunks, mirrors, unified=False):
    from collections import defaultdict
    from io import BytesIO
    from PIL import Image
    from reconstruct import PROJECT, data, rt, survey
    from room_alignment import transform_for
    from camera_views import add_views

    binary = bytearray()
    doc = dict(
        asset=dict(version="2.0"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0)],
        meshes=[dict(primitives=[])],
        bufferViews=[],
        accessors=[],
        images=[],
        textures=[],
        materials=[],
        extensionsUsed=["KHR_materials_unlit"],
    )

    def view(blob):
        binary.extend(b"\0" * (-len(binary) % 4))
        index = len(doc["bufferViews"])
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(binary), byteLength=len(blob))
        )
        binary.extend(blob)
        return index

    def accessor(array, kind, component):
        desc = dict(
            bufferView=view(array.tobytes()),
            componentType=component,
            count=len(array),
            type=kind,
        )
        if kind == "VEC3":
            desc.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        doc["accessors"].append(desc)
        return len(doc["accessors"]) - 1

    def geometry(xyz, faces, material, uv=None):
        pos = xyz[:, [0, 2, 1]].astype("<f4")
        pos[:, 2] *= -1
        attrs = dict(POSITION=accessor(pos, "VEC3", 5126))
        if uv is not None:
            attrs["TEXCOORD_0"] = accessor(uv.astype("<f4"), "VEC2", 5126)
        indices = accessor(faces.astype("<u4").ravel(), "SCALAR", 5125)
        doc["meshes"][0]["primitives"].append(
            dict(attributes=attrs, indices=indices, material=material)
        )

    groups = defaultdict(list)
    photo_pixels = defaultdict(list)
    for xyz, values, faces, n in chunks:
        if len(faces):
            groups[n].append((xyz, faces))
            photo_pixels[n].append(
                values if values is not None and values.shape[1] == 2 else None
            )
    for n, parts in groups.items():
        xyz = np.concatenate([p for p, _ in parts])
        offsets = np.cumsum([0] + [len(p) for p, _ in parts[:-1]])
        faces = np.concatenate([f + o for (_, f), o in zip(parts, offsets)])
        i = survey.index[n]
        local = xyz
        if unified:
            from registration import world_from_source

            R, t, scale = world_from_source(n)
            local = (xyz - t) @ R / scale
        elif path.stem == "house" and data["component"][i] == "upper_storey_0":
            R, t, scale = transform_for(n)
            local = xyz @ R.T * scale + t
        pc = local @ rt[i, :, :3].T + rt[i, :, 3]
        nd = pc[:, :2] / pc[:, 2:]
        K = data["K"][i]
        xy = (
            nd
            * (1 + data["k1"][i] * np.sum(nd**2, axis=1, keepdims=True))
            * np.diag(K)[:2]
            + K[:2, 2]
        )
        with Image.open(PROJECT / "photos" / str(data["names"][i])) as img:
            xy *= np.asarray(img.size) / data["wh"][i]
            for start, pixels in zip(offsets, photo_pixels[n]):
                if pixels is not None:
                    xy[start : start + len(pixels)] = pixels
            lo = np.maximum(0, np.floor(xy.min(axis=0)).astype(int) - 2)
            hi = np.minimum(img.size, np.ceil(xy.max(axis=0)).astype(int) + 3)
            tile = img.crop((*lo, *hi))
            uv = np.clip((xy - lo + 0.5) / (hi - lo), 0, 1)
            tile.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            jpeg = BytesIO()
            tile.save(jpeg, format="JPEG", quality=90)
        k = len(doc["images"])
        doc["images"].append(
            dict(
                name=f"Photo {n:05d}",
                bufferView=view(jpeg.getvalue()),
                mimeType="image/jpeg",
            )
        )
        doc["textures"].append(dict(source=k))
        doc["materials"].append(
            dict(
                doubleSided=False,
                extensions={"KHR_materials_unlit": {}},
                pbrMetallicRoughness=dict(
                    baseColorTexture=dict(index=k), metallicFactor=0
                ),
            )
        )
        geometry(xyz, faces, k, uv)
    if mirrors:
        k = len(doc["materials"])
        doc["materials"].append(
            dict(
                name="Measured mirrors",
                doubleSided=True,
                pbrMetallicRoughness=dict(
                    baseColorFactor=[0.55, 0.55, 0.55, 1],
                    metallicFactor=1,
                    roughnessFactor=0.04,
                ),
            )
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        geometry(
            np.concatenate(mirrors),
            np.concatenate([faces + 4 * i for i in range(len(mirrors))]),
            k,
        )
    if unified:
        doc["extras"] = {"unified": True}
    add_views(doc, path.stem, unified)
    if unified:
        from camera_views import add_house_overview

        add_house_overview(doc)
    from level import level_scene

    level_scene(doc, path.stem)
    doc["buffers"] = [dict(byteLength=len(binary))]
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    tmp = path.with_suffix(".partial.glb")
    with tmp.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(binary)))
        f.write(struct.pack("<I4s", len(header), b"JSON") + header)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        f.write(binary)
    tmp.replace(path)
    print(path.name, len(groups), "photographic textures", flush=True)

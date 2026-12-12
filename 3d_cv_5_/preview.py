"""Render exported GLB surfaces in calibrated views using a perspective-correct z-buffer."""

import ctypes
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reconstruct import HERE, PROJECT, data, survey, rt
from room_alignment import transform_for


@lru_cache(1)
def raster():
    with TemporaryDirectory() as work:
        lib = Path(work) / "raster.so"
        subprocess.run(
            [
                "c++",
                "-O2",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(HERE / "raster.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).draw
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [
        ptr,
        ptr,
        integer,
        ptr,
        ptr,
        integer,
        integer,
        ptr,
        ptr,
        integer,
        integer,
        integer,
    ]
    fn.restype = None
    return fn


def render(path, n, width=960, level_view=False, overview=False):
    i = survey.index[n]
    height = width * 3 // 4
    rgb = np.full((height, width, 3), 34, np.uint8)
    zbuf = np.full((height, width), np.inf, np.float32)
    with path.open("rb") as f:
        assert struct.unpack("<4sII", f.read(12)) == (b"glTF", 2, path.stat().st_size)
        size, kind = struct.unpack("<I4s", f.read(8))
        doc = json.loads(f.read(size))
        size, kind = struct.unpack("<I4s", f.read(8))
        blob = f.read(size)
        assert len(blob) == size and kind == b"BIN\0"

    def block(k):
        view = doc["bufferViews"][k]
        start = view.get("byteOffset", 0)
        return memoryview(blob)[start : start + view["byteLength"]]

    def array(k):
        a = doc["accessors"][k]
        dtype = {5121: "u1", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        return np.frombuffer(block(a["bufferView"]), dtype).reshape(a["count"], -1)

    K = data["K"][i] * (width / data["wh"][i, 0])
    pose = rt[i]
    if level_view:
        from scipy.spatial.transform import Rotation

        root = doc["nodes"][doc["scenes"][0]["nodes"][0]]
        world_up = (
            Rotation.from_quat(root.get("rotation", [0, 0, 0, 1]))
            .inv()
            .apply([0, 1, 0])
        )
        up = np.array([world_up[0], -world_up[2], world_up[1]])
        forward = pose[2, :3]
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        orient = np.stack([right, np.cross(forward, right), forward])
        pose = np.column_stack([orient, -orient @ data["centers"][i]])
        K = np.array(
            [[width * 0.57, 0, width / 2], [0, width * 0.57, height / 2], [0, 0, 1]]
        )
    if overview:
        center = np.array([18.0, 25.0, 19.0])
        target = np.array([0.0, 6.0, 2.5])
        forward = target - center
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        orient = np.stack([right, np.cross(forward, right), forward])
        pose = np.column_stack([orient, -orient @ center])
        K = np.array(
            [[1.25 * width, 0, width / 2], [0, 1.25 * width, height / 2], [0, 0, 1]]
        )
    # Mesh and source cameras share the same scene-level levelling rotation.
    for prim in doc["meshes"][0]["primitives"]:
        attrs = prim["attributes"]
        xyz = array(attrs["POSITION"])[:, [0, 2, 1]].copy()
        xyz[:, 1] *= -1
        if overview:
            pass
        elif doc.get("extras", {}).get("unified"):
            from registration import world_from_source

            R, t, s = world_from_source(n)
            xyz = (xyz - t) @ R / s
        elif data["component"][i] == "upper_storey_0" and path.stem == "house":
            R, t, s = transform_for(n)
            xyz = xyz @ R.T * s + t
        pc = xyz @ pose[:, :3].T + pose[:, 3]
        nd = pc[:, :2] / np.maximum(0.05, pc[:, 2:])
        radial = 0 if level_view or overview else data["k1"][i]
        uv = (
            nd * (1 + radial * np.sum(nd**2, axis=1, keepdims=True)) * np.diag(K)[:2]
            + K[:2, 2]
        )
        faces = array(prim["indices"]).reshape(-1, 3)
        assert np.isfinite(xyz).all() and faces.max() < len(xyz)
        screen = np.ascontiguousarray(
            np.column_stack([np.clip(uv, -1e6, 1e6), pc[:, 2]]), np.float32
        )
        # Discard off-screen patches before decoding their photographs.
        if not (
            (pc[:, 2] > 0.05)
            & (uv[:, 0] > -32)
            & (uv[:, 0] < width + 32)
            & (uv[:, 1] > -32)
            & (uv[:, 1] < height + 32)
        ).any():
            continue
        tex = np.empty((0, 0, 3), np.uint8)
        if "TEXCOORD_0" in attrs:
            attr = array(attrs["TEXCOORD_0"])
            mat = doc["materials"][prim["material"]]["pbrMetallicRoughness"]
            source = doc["textures"][mat["baseColorTexture"]["index"]]["source"]
            with Image.open(
                BytesIO(block(doc["images"][source]["bufferView"]))
            ) as image:
                tex = np.asarray(image.convert("RGB"))
        elif "COLOR_0" in attrs:
            attr = array(attrs["COLOR_0"])[:, :3].astype(np.float32) / 255
        else:
            attr = np.full((len(xyz), 3), 0.55, np.float32)
        attr = np.ascontiguousarray(attr, np.float32)
        raster()(
            screen.ctypes.data,
            faces.ctypes.data,
            len(faces),
            attr.ctypes.data,
            tex.ctypes.data,
            tex.shape[1],
            tex.shape[0],
            rgb.ctypes.data,
            zbuf.ctypes.data,
            width,
            height,
            int(not doc["materials"][prim["material"]].get("doubleSided", False)),
        )
    return rgb, np.isfinite(zbuf)


def comparison(previous=None):
    rows = 3 if previous else 2
    row_height = 620 if previous else 450
    sheet = Image.new("RGB", (1260, rows * row_height), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for col, (n, model) in enumerate(
        [(10, "house"), (497, "house"), (698, "house"), (156, "facade_local")]
    ):
        filename = model + ".glb"
        photo = (
            Image.open(PROJECT / "photos" / f"frame_{n:05d}.jpg")
            .convert("RGB")
            .resize((960, 720), Image.Resampling.LANCZOS)
        )
        views = [(f"Фото {n:05d}", photo)]
        ref = np.asarray(photo).astype(np.int16)
        samples = []
        for label, folder in ([("Предыдущая версия", previous)] if previous else []) + [
            ("Фототекстуры", HERE)
        ]:
            rgb, mask = render(folder / filename, n)
            err = np.abs(rgb.astype(np.int16) - ref).mean(axis=2)
            print(
                n,
                label,
                "coverage",
                round(mask.mean() * 100, 1),
                "mean RGB error on surface",
                round(err[mask].mean(), 2),
                flush=True,
            )
            samples.append((rgb, mask))
            views.append((label, Image.fromarray(rgb)))
        if previous:
            common = samples[0][1] & samples[1][1]
            interior = cv.erode(
                common.astype(np.uint8), np.ones((3, 3), np.uint8)
            ).astype(bool)
            target = cv.cvtColor(ref.astype(np.uint8), cv.COLOR_RGB2GRAY).astype(
                np.float32
            )

            def gradient(gray):
                return np.stack(
                    [
                        cv.Sobel(gray, -1, 1, 0, scale=0.125),
                        cv.Sobel(gray, -1, 0, 1, scale=0.125),
                    ],
                    axis=-1,
                )

            truth = gradient(target)
            edges = interior & (np.linalg.norm(truth, axis=2) > 12)
            for image, _ in samples:
                gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.float32)
                print(
                    n,
                    "common RGB",
                    round(np.abs(image.astype(np.int16) - ref)[common].mean(), 2),
                    "edge residual",
                    round(
                        np.linalg.norm(gradient(gray) - truth, axis=2)[edges].mean(), 2
                    ),
                    flush=True,
                )
        for row, (label, img) in enumerate(views):
            img = img.transpose(Image.Transpose.ROTATE_270)
            details = [(330, 594), (390, 657), (240, 390), (315, 378)]
            cx, cy = details[col]
            box = (cx - 153, cy - 78, cx + 153, cy + 78)
            if previous:
                detail = img.crop(box)
                sheet.paste(detail, (315 * col, row_height * row + 454))
            img.thumbnail((312, 416))
            if previous:
                ratio = img.width / 720
                ImageDraw.Draw(img).rectangle(
                    [round(v * ratio) for v in box], outline=(247, 187, 74), width=1
                )
            draw.text(
                (315 * col + 4, row_height * row + 6), label, fill="black", font=font
            )
            sheet.paste(img, (315 * col, row_height * row + 28))
    sheet.save(
        HERE / ("texture_comparison.jpg" if previous else "comparison.jpg"), quality=94
    )

    if previous:
        sheet = Image.new("RGB", (1408, 560), "white")
        for j, (folder, label) in enumerate(
            [
                (previous, "Предыдущая модель"),
                (HERE, "После выравнивания по оконным косякам"),
            ]
        ):
            rgb, _ = render(folder / "facade_local.glb", 156, 704, True)
            sheet.paste(Image.fromarray(rgb), (704 * j, 32))
            ImageDraw.Draw(sheet).text((704 * j + 6, 3), label, font=font, fill="black")
        sheet.save(HERE / "facade_alignment.jpg", quality=94)


if __name__ == "__main__":
    import sys

    comparison(Path(sys.argv[1]) if len(sys.argv) > 1 else None)

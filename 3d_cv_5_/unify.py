"""Combine registered photo surfaces in the main survey's Z-up frame."""

import json
import struct
import numpy as np
from reconstruct import HERE
from registration import world_from_source
from surface import glb


def assemble(directory, output):
    chunks, mirrors = [], []
    for model in ("house", "facade_local", "bathroom_local"):
        with (directory / (model + ".glb")).open("rb") as file:
            file.seek(12)
            length, _ = struct.unpack("<I4s", file.read(8))
            document = json.loads(file.read(length))
            file.read(8)
            binary = file.read()
        if document.get("extras", {}).get("unified"):
            raise ValueError("Expected the original main survey before registration")

        def array(index, dtype, columns):
            accessor = document["accessors"][index]
            view = document["bufferViews"][accessor["bufferView"]]
            return np.frombuffer(
                binary, dtype, accessor["count"] * columns, view["byteOffset"]
            ).reshape(-1, columns)

        for primitive in document["meshes"][0]["primitives"]:
            attributes = primitive["attributes"]
            xyz = array(attributes["POSITION"], "<f4", 3)[:, [0, 2, 1]].copy()
            xyz[:, 1] *= -1
            if "TEXCOORD_0" not in attributes:
                mirrors.extend(xyz.reshape(-1, 4, 3))
                continue
            material = document["materials"][primitive["material"]]
            texture = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            image = document["images"][document["textures"][texture]["source"]]
            number = int(image["name"].split()[-1])
            if model == "house" and 925 <= number <= 929:
                from room_alignment import transform_for

                r, t, s = transform_for(number)
                xyz = s * xyz @ r.T + t
            if 925 <= number <= 929 or model != "house" or 450 <= number <= 459:
                rotation, offset, scale = world_from_source(number)
                xyz = scale * xyz @ rotation.T + offset
            else:
                from pose_refinement import correction

                rotation, offset = correction(number)
                xyz = xyz @ rotation.T + offset
            if model == "facade_local" or 72 <= number <= 81:
                from exterior_constraints import constrain

                xyz = constrain(xyz, number, model)
            faces = array(primitive["indices"], "<u4", 1).reshape(-1, 3)
            if model == "facade_local":
                from exterior_constraints import supported_facade

                xyz, faces = supported_facade(xyz, faces)
            chunks.append((xyz, None, faces, number))
    from exterior_constraints import photographed_eave
    from colmap_patches import read

    chunks.append(photographed_eave())
    chunks.extend(read(HERE / "colmap_observations.npz"))
    glb(output, chunks, mirrors, unified=True)


if __name__ == "__main__":
    assemble(HERE, HERE / "house.glb")

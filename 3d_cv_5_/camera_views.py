"""glTF cameras for inspecting the reconstruction from photographed viewpoints."""

import numpy as np
from reconstruct import data, number, rt


def add_views(document, model, unified=False):
    samples = (
        [
            (156, "Bay windows", True),
            (154, "Courtyard wall", True),
            (160, "Balcony", True),
        ]
        if model == "facade_local"
        else [
            (10, "Entrance path", True),
            (19, "Porch", True),
            (76, "Side wall", False),
            (497, "Kitchen", True),
            (698, "Upper landing", True),
        ]
    )
    if model == "bathroom_local":
        samples = [(954, "Bathroom", False)]
    if model == "house":
        samples.extend([(838, "Green bedroom", True), (876, "Peach bedroom", True)])
    if unified:
        samples.extend([(156, "Courtyard", True), (954, "Bathroom", False)])
    document["cameras"] = []
    for n, label, portrait in samples:
        i = int(np.flatnonzero(number == n)[0])
        basis = rt[i, :, :3].T
        center = data["centers"][i]
        if unified:
            from registration import world_from_source

            R, t, scale = world_from_source(n)
            basis = R @ basis
            center = scale * R @ center + t
        elif data["component"][i] == "upper_storey_0" and model == "house":
            from room_alignment import transform_for

            R, t, scale = transform_for(n)
            basis = R.T @ basis
            center = (center - t) @ R / scale
        right, down, forward = basis.T
        orientation = np.column_stack(
            [-down, -right, -forward] if portrait else [right, -down, -forward]
        )
        pose = np.eye(4)
        conversion = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        pose[:3, :3] = conversion @ orientation
        pose[:3, 3] = conversion @ center
        w, h = data["wh"][i]
        width, height = (h, w) if portrait else (w, h)
        focal = data["K"][i, 0, 0] if portrait else data["K"][i, 1, 1]
        name = f"{n:05d} {label}"
        document["scenes"][0]["nodes"].append(len(document["nodes"]))
        document["nodes"].append(
            dict(
                name=name,
                camera=len(document["cameras"]),
                matrix=pose.T.ravel().tolist(),
            )
        )
        document["cameras"].append(
            dict(
                name=name,
                type="perspective",
                perspective=dict(
                    yfov=2 * np.arctan(height / (2 * focal)),
                    aspectRatio=width / height,
                    znear=0.03,
                ),
            )
        )


def add_house_overview(document):
    center = np.array([18.0, 25.0, 19.0])
    forward = np.array([0.0, 6.0, 2.5]) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    basis = np.column_stack([right, np.cross(right, forward), -forward])
    convert = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    pose = np.eye(4)
    pose[:3, :3] = convert @ basis
    pose[:3, 3] = convert @ center
    name = "House overview"
    document["scenes"][0]["nodes"].append(len(document["nodes"]))
    document["nodes"].append(
        dict(name=name, camera=len(document["cameras"]), matrix=pose.T.ravel().tolist())
    )
    document["cameras"].append(
        dict(
            name=name,
            type="perspective",
            perspective=dict(yfov=2 * np.arctan(0.3), aspectRatio=4 / 3, znear=0.05),
        )
    )

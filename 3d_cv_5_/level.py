"""Estimate local vertical from calibrated images of window and door jambs."""

import numpy as np
from scipy.spatial.transform import Rotation
from reconstruct import rt, survey
from wall_controls import WING, BAY, LEFT_BAY, rays

BATH = {
    954: (False, [(340, 86), (440, 87), (321, 318), (411, 330)]),
    955: (False, [(360, 94), (465, 87), (351, 330), (449, 343)]),
    958: (True, [(223, 116), (353, 122), (220, 456), (333, 456)]),
    960: (True, [(181, 75), (356, 85), (196, 548), (346, 528)]),
}


def vertical(model):
    observations = [BATH] if model == "bathroom_local" else [WING, BAY, LEFT_BAY]
    normals, signs, frames = [], [], []
    for obs in observations:
        for n, (portrait, points) in obs.items():
            R = rt[survey.index[n], :, :3]
            dirs = rays(n, points, portrait) @ R
            for top, bottom in [(0, 2), (1, 3)]:
                normal = np.cross(dirs[top], dirs[bottom])
                normals.append(normal / np.linalg.norm(normal))
                signs.append(dirs[top] - dirs[bottom])
                frames.append(n)
    normals = np.array(normals)

    def fit(normals):
        weights = np.ones(len(normals))
        for _ in range(5):
            up = np.linalg.svd(normals * weights[:, None], full_matrices=False)[2][-1]
            weights = 1 / np.sqrt(1 + (normals @ up / 0.02) ** 2)
        return up * np.sign(np.median(np.array(signs) @ up))

    up = fit(normals)
    deviations = []
    for n in np.unique(frames):
        test = np.array(frames) == n
        pred = fit(normals[~test])
        deviations.extend(np.rad2deg(np.arcsin(np.abs(normals[test] @ pred))))
    return up, np.median(deviations)


def rotation_to_up(up, target):
    axis = np.cross(up, target)
    angle = np.arctan2(np.linalg.norm(axis), up @ target)
    return Rotation.from_rotvec(
        axis / max(np.linalg.norm(axis), 1e-12) * angle
    ).as_matrix()


def level_scene(doc, model):
    if model == "house":
        return
    up, error = vertical(model)
    gltf_up = up[[0, 2, 1]] * np.array([1, 1, -1])
    target = np.array([0.0, 1.0, 0.0])
    axis = np.cross(gltf_up, target)
    angle = np.arctan2(np.linalg.norm(axis), gltf_up @ target)
    q = Rotation.from_matrix(rotation_to_up(gltf_up, target)).as_quat()
    scene = doc["scenes"][0]
    doc["nodes"].append(
        dict(name="Measured vertical", rotation=q.tolist(), children=scene["nodes"])
    )
    scene["nodes"] = [len(doc["nodes"]) - 1]
    print(
        model,
        "rotation",
        round(np.rad2deg(angle), 2),
        "held-out line residual",
        round(error, 2),
        flush=True,
    )

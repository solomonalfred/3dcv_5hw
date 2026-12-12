"""Shared calibrated cameras, image loading, mirror masks and cloud export."""

from functools import lru_cache
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "3d_cv_5"
sys.path.insert(0, str(PROJECT / "reconstruction"))
from upper_survey import fit

poses = PROJECT / "reconstruction/surveys.npz"
data = np.load(poses)
upper = fit(poses)[1:4]
names = data["names"]
number = np.array([int(Path(n).stem.split("_")[1]) for n in names])
rt = data["Rt"]
cv.setNumThreads(3)


@lru_cache(12)
def frame(i):
    image = cv.imread(
        str(PROJECT / "photos" / names[i]),
        cv.IMREAD_REDUCED_COLOR_2 | cv.IMREAD_IGNORE_ORIENTATION,
    )
    image = cv.resize(image, (960, 720), interpolation=cv.INTER_AREA)
    return image, cv.cvtColor(image, cv.COLOR_BGR2GRAY)


# Project each reconstructed physical frame into nearby cameras from the same room.
from mirrors import fit_mirrors
from survey import Survey

planes = fit_mirrors(poses)
survey = Survey(poses)
masks = {}
for anchor, corners, error in planes:
    idx = survey.index[anchor]
    for i in np.flatnonzero(
        (np.abs(number - anchor) < 22) & (data["component"] == data["component"][idx])
    ):
        uv, z = survey.project(number[i], corners)
        uv *= 960 / data["wh"][i, 0]
        if (
            (z > 0).all()
            and np.all(uv.max(axis=0) > 0)
            and np.all(uv.min(axis=0) < [960, 720])
        ):
            masks[i] = uv.astype(np.float32).reshape(-1, 1, 2)


def visible(i, p):
    if i not in masks:
        return np.ones(len(p), bool)
    mask = np.ones_like(frame(i)[1])
    cv.fillConvexPoly(mask, masks[i].astype(np.int32), 0)
    mask = cv.erode(mask, np.ones((9, 9), np.uint8))
    xy = np.rint(p[:, 0]).astype(int)
    return (
        mask[xy[:, 1].clip(0, mask.shape[0] - 1), xy[:, 0].clip(0, mask.shape[1] - 1)]
        > 0
    )


def save(path, chunks, voxel):
    points, colors = map(np.concatenate, zip(*chunks))
    _, ids = np.unique(
        np.floor(points / voxel).astype(np.int64), axis=0, return_index=True
    )
    records = np.empty(len(ids), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    records["xyz"], records["rgb"] = points[ids], colors[ids]
    with path.open("wb") as f:
        f.write(
            (
                f"ply\nformat binary_little_endian 1.0\nelement vertex {len(ids)}\n"
                "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                "property uchar green\nproperty uchar blue\nend_header\n"
            ).encode()
        )
        records.tofile(f)
    print(path.name, len(ids), flush=True)

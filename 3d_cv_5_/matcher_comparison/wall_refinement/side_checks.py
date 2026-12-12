"""Render independently held-back views of the walkway and compare its geometry with a second sparse solve."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pycolmap
from scipy.spatial.transform import Rotation
from common import (
    OUT,
    PREVIOUS,
    DEST,
    ROOMS,
    EXTERIOR,
    WALLS,
    ZUP,
    unpack,
    render,
    read,
    project,
)
from compare import score_image, view
from west_survey import Survey, AREA, TEST
from walkway import POLYS, raw, mask, plaster
from package import upright
from check_runs import ply, walls
from sweep import METHODS

CHECKMASK = {
    91: (
        [(1, 1), (162, 1), (151, 127), (0, 128)],
        [
            [(46, 0), (78, 0), (77, 86), (46, 86)],
            [(1, 35), (36, 23), (37, 59), (1, 60)],
        ],
    ),
    97: (
        [(1, 0), (191, 0), (191, 255), (1, 255)],
        [[(0, 0), (70, 0), (84, 171), (0, 176)]],
    ),
    102: ([(0, 0), (191, 0), (191, 255), (0, 255)], []),
}


def validate_sparse():
    s = Survey()
    p = Path(__file__).resolve().parents[2] / "colmap_components/exterior/sparse/5"
    m = pycolmap.Reconstruction(p)
    ims = {int(im.name[6:11]): im for im in m.images.values()}
    names = [n for n in ims if 89 <= n <= 103 and n not in TEST]
    a = np.stack([ims[n].projection_center() for n in names])
    b = np.stack([s.camera(n)["C"] for n in names])
    r = (
        Rotation.from_matrix(
            np.stack(
                [
                    s.camera(n)["B"] @ ims[n].cam_from_world().rotation.matrix()
                    for n in names
                ]
            )
        )
        .mean()
        .as_matrix()
    )
    x = a @ r.T
    scale = ((x - x.mean(0)) * (b - b.mean(0))).sum() / np.square(x - x.mean(0)).sum()
    shift = b.mean(0) - scale * x.mean(0)
    q = {}
    for n in sorted(set(POLYS) & ims.keys()):
        im = ims[n]
        k = m.camera(im.camera_id)
        pts = [v for v in im.points2D if v.has_point3D()]
        xy = np.stack([v.xy for v in pts]) * 960 / k.width
        x, y = np.floor(xy).astype("i4").T
        x = x.clip(0, 959)
        y = y.clip(0, 719)
        from common import image

        ok = (mask(n)[y, x] > 0) & plaster(image(n)[y, x])
        for v in np.asarray(pts, dtype=object)[ok]:
            pt = m.point3D(v.point3D_id)
            if pt.track.length() >= 3:
                q[v.point3D_id] = pt.xyz @ r.T * scale + shift
    spec = json.loads((DEST / "walkway_survey.json").read_text())
    w = np.stack(list(q.values()))
    dist = w[:, :2] @ spec["normal"] - spec["offset"]
    ok = abs(dist) < 0.16
    w = w[ok]
    dist = dist[ok]
    _, ix = np.unique(np.floor(w / 0.04).astype("i4"), axis=0, return_index=True)
    w = w[ix]
    dist = dist[ix]
    axis = np.linalg.svd(w - w.mean(0), full_matrices=False)[2][-1]
    result = dict(
        component="colmap_components/exterior/sparse/5",
        component_images=len(ims),
        component_points=m.num_points3D(),
        aligned_centers=len(names),
        median_center_error_m=float(
            np.median(np.linalg.norm((a @ r.T * scale + shift) - b, axis=1))
        ),
        distinct_surface_samples=len(w),
        median_distance_to_exported_wall_m=float(np.median(abs(dist))),
        estimated_tilt_deg=float(abs(np.degrees(np.arcsin(axis[2])))),
    )
    (DEST / "walkway_second_component.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


def source(n):
    s = Survey()
    c = s.camera(n)
    row = dict(
        n=n,
        basis=c["B"],
        center=c["C"],
        params=[c["K"][0, 0], *c["K"][:2, 2], c["D"][0]],
        mirror=[],
    )
    pose, ref, valid = view(row)
    ma = np.zeros((720, 960), "u1")
    outer, holes = CHECKMASK[n]
    cv.fillPoly(ma, [raw(n, outer).astype("i4")], 1)
    for hole in holes:
        cv.fillPoly(ma, [raw(n, hole).astype("i4")], 0)
    center, b, k, w, h = pose
    y, x = np.indices((h, w))
    p = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3) @ np.linalg.inv(k).T
    uv, _ = project(c, (p @ b.T + center) @ ZUP)
    mask2 = (
        cv.remap(ma, (uv - 0.5).reshape(h, w, 2).astype("f4"), None, cv.INTER_NEAREST)
        > 0
    )
    return (
        pose,
        ref,
        valid & mask2 & plaster(ref[:, :, ::-1].reshape(-1, 3)).reshape(h, w),
    )


def check(path):
    path = Path(path)
    geom = unpack(path)
    scores = {}
    for n in CHECKMASK:
        pose, ref, mask = source(n)
        im, _ = render(geom, *pose)
        im.save(DEST / "views" / f"{path.stem}_{n}.jpg", quality=95)
        Image.fromarray(ref).save(DEST / "views" / f"photo_{n}.jpg", quality=95)
        scores[n] = score_image(np.asarray(im), ref, mask)[0]
    (DEST / (path.stem + "_west_views.json")).write_text(json.dumps(scores, indent=2))
    print(
        path.stem,
        [
            (n, round(s["coverage"], 3), round(s["photo_agreement"], 3))
            for n, s in scores.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    import sys

    cv.setNumThreads(1)
    files = [Path(v) for v in sys.argv[1:]]
    if not files:
        validate_sparse()
        files = [OUT / PREVIOUS, DEST / "house_FlexGlue_SGBM_walls.glb"] + [
            DEST / f"house_{m}_SGBM_walkway.glb" for m in METHODS
        ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(check, files))

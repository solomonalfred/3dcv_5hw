"""Use identical camera centers across earlier and corrected exports when comparing methods."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np
from common import OUT, PREVIOUS, DEST, unpack, render, read
from check_runs import camera_sets, true_side_row, ply
from compare import score_image, view


def correct(path):
    path = Path(path)
    stats = json.loads((DEST / (path.stem + "_checked.json")).read_text())
    geom = unpack(path)
    for group, rows in camera_sets().items():
        if "Side wall" not in rows:
            continue
        row = true_side_row(rows["Side wall"])
        pos, ref, valid = view(row)
        im, _ = render(geom, *pos)
        m = score_image(np.asarray(im), ref, valid)[0]
        allrows = dict(stats[group])
        allrows["Side wall"] = m
        stats[group + "_site_median"] = float(
            np.median([q["photo_agreement"] for q in allrows.values()])
        )
        stats[group + "_site_side"] = m
        if group in ("extra12", "facade3"):
            im.save(DEST / "views" / f"{path.stem}_site_{row['n']}.jpg", quality=94)
    return path.name, {k: v for k, v in stats.items() if "_site_" in k}


def baseline_cloud():
    p = DEST / "Dense_SGBM_pairs.glb"
    d, b = read(p)
    counts = []
    for pr in d["meshes"][0]["primitives"]:
        assert pr["mode"] == 0
        ac = d["accessors"][pr["attributes"]["POSITION"]]
        col = d["accessors"][pr["attributes"]["COLOR_0"]]
        bv = d["bufferViews"][ac["bufferView"]]
        w = np.frombuffer(
            b, dtype="<f4", count=ac["count"] * 3, offset=bv["byteOffset"]
        ).reshape(-1, 3)
        assert np.isfinite(w).all() and len(w) == col["count"] and len(w)
        counts.append(len(w))
    cloud = ply(p.with_suffix(".ply"))
    rec = json.loads((DEST / "sgbm_pairs.json").read_text())
    assert len(rec) == len(counts) == 17
    return dict(
        blocks=len(counts),
        glb_points=sum(counts),
        fused_ply_points=len(cloud),
        contributing_pairs=sum(v["pairs"] for v in rec.values()),
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    files = [OUT / PREVIOUS] + sorted(DEST.glob("house*.glb"))
    with ProcessPoolExecutor(max_workers=2) as pool:
        stats = dict(pool.map(correct, files))
    (DEST / "common_camera_scores.json").write_text(json.dumps(stats, indent=2))
    (DEST / "sgbm_baseline_checked.json").write_text(
        json.dumps(baseline_cloud(), indent=2)
    )

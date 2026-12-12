"""960 × 720 SGBM with backward reprojection and a second-view depth check."""

import json
import cv2 as cv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from common import EXCLUDED, CACHE_ROOT, ROOMS, RECIPE, calibration
from stereo_house import views_for, estimate_depth


def run(label):
    cv.setNumThreads(1)
    target = CACHE_ROOT / label
    target.mkdir(exist_ok=True)
    file = target / "native.json"
    if file.exists():
        return
    rows = ROOMS[label]
    cams = {r["n"]: calibration(r) for r in rows}
    method = RECIPE[label]["method"]
    views = views_for(method, rows, EXCLUDED, cams, 960)
    maps, meta = estimate_depth(
        views, target, neighbors=5, threads=3, min_sources=1, tolerance=0.014, cycle=1.1
    )
    meta["method"] = method
    file.write_text(json.dumps(meta))
    print("Completed", label, len(maps), flush=True)


if __name__ == "__main__":
    order = sorted(
        ROOMS,
        key=lambda l: (
            l not in {"Side wall", "Entrance", "Bay windows", "Front return"},
            l,
        ),
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, order, chunksize=1))

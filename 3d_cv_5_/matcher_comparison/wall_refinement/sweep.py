"""Re-estimate dense depth separately for three matchers on the same cameras."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2 as cv
import numpy as np

from common import CACHE_ROOT, EXCLUDED, RECIPE, ROOMS, calibration, image
from stereo_house import estimate_depth, views_for
from match import WEIGHTS

METHODS = ("LoMa", "FlexGlue", "XFeatStar")


def directory(method, label):
    if RECIPE[label]["method"] == method:
        return CACHE_ROOT / label
    return CACHE_ROOT / method / label


@lru_cache(1)
def extractor():
    import torch

    sys.path.insert(0, str(WEIGHTS / "xfeat_repo"))
    from modules.xfeat import XFeat

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    return XFeat(top_k=4096)


@lru_cache(4)
def dense_features(n):
    model = extractor()
    photo = cv.cvtColor(image(n), cv.COLOR_BGR2RGB)
    return model.detectAndComputeDense(model.parse_input(photo), top_k=4096)


def star_pair(a, b):
    location = CACHE_ROOT / "xfeat_star_pairs"
    location.mkdir(exist_ok=True)
    file = location / f"{a}_{b}.npz"
    if not file.exists():
        model = extractor()
        first, second = dense_features(a), dense_features(b)
        pairs = model.batch_match(first["descriptors"], second["descriptors"])
        xy = model.refine_matches(first, second, pairs, batch_idx=0).cpu().numpy() + 0.5
        from match import save

        save(file, xy=xy)
    with np.load(file) as data:
        xy = data["xy"].astype("f8")
    return xy[:, :2], xy[:, 2:]


def estimate(job):
    cv.setNumThreads(1)
    method, label = job
    folder = directory(method, label)
    folder.mkdir(exist_ok=True, parents=True)
    marker = folder / "native.json"
    if marker.is_file():
        return
    rows = ROOMS[label]
    cams = {r["n"]: calibration(r) for r in rows}
    views = views_for(
        method, rows, EXCLUDED, cams, 960, star_pair if method == "XFeatStar" else None
    )
    _, meta = estimate_depth(
        views, folder, neighbors=5, threads=2, min_sources=1, tolerance=0.014, cycle=1.1
    )
    meta["method"] = method
    marker.write_text(json.dumps(meta))
    print("Completed", method, label, flush=True)


if __name__ == "__main__":
    methods = sys.argv[1:] or METHODS
    jobs = [(m, label) for m in methods for label in ROOMS]
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(estimate, jobs, chunksize=1))

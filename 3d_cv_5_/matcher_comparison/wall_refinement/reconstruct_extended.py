"""Recompute the extended house from course photographs, calibrated tracks, and the previous house."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "gpu/points_4096/wall_refinement"
PRIOR = DATA / "house_FlexGlue_COLMAP_walkway_v4.glb"
PRIOR_SHA = "feea15dccdccf02bc865e9e56daca92f826eb12fc1cd41f91282b743f2e77487"
URL = "https://github.com/solomonalfred/3dcv_5hw/releases/download/v1.0.0/house.glb"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_previous(local):
    if PRIOR.is_file() and digest(PRIOR) == PRIOR_SHA:
        return
    with tempfile.NamedTemporaryFile(dir=DATA, delete=False) as t:
        tmp = Path(t.name)
    try:
        if local:
            shutil.copyfile(local, tmp)
        else:
            with urlopen(URL, timeout=180) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
        if digest(tmp) != PRIOR_SHA:
            raise ValueError("Previous house checksum mismatch")
        tmp.replace(PRIOR)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "photos",
        type=Path,
        help="Directory containing frame_00000.jpg and the remaining course photographs",
    )
    parser.add_argument(
        "--base-house", type=Path, help="Optional local copy of the v1.0.0 house.glb"
    )
    parser.add_argument("--work", type=Path, default=HERE.parent / "gpu/extended_cache")
    args = parser.parse_args()
    photos = args.photos.resolve()
    work = args.work.resolve()
    if not (photos / "frame_00000.jpg").is_file():
        parser.error("Course photos directory must contain frame_00000.jpg")
    ensure_previous(args.base_house)
    env = {
        **os.environ,
        "HOUSE_PHOTOS": str(photos),
        "HOUSE_OUTPUT": str(DATA.parent),
        "HOUSE_DETAIL_CACHE": str(work),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    captures = DATA / "extended/calibrated/loftr_pairs"
    cache = work / "extended/five_views"
    cache.mkdir(parents=True, exist_ok=True)
    for f in captures.glob("*.npz"):
        if not (cache / f.name).is_file():
            shutil.copyfile(f, cache / f.name)
    jobs = [
        "rear_bay",
        "front_roof",
        "rear_garden",
        "living",
        "front_return",
        "green",
        "hall",
        "peach",
        "study",
        "kitchen",
    ]

    def run(script, *params):
        subprocess.run(
            [sys.executable, str(HERE / (script + ".py")), *params], env=env, check=True
        )

    for script in ("extended_views", "extended_mesh", "extended_planes"):
        run(script, *jobs)
    for script in ("extended_survey", "extended_roof", "extended_tracks"):
        run(script)
    run("extended_export", "pack", "five_views")
    run("extended_visibility", "five_views")
    run("extended_jambs")
    run("extended_rooms")
    run("extended_elevations")
    run("extended_export", "audit", "elevations")
    print(DATA / "extended/house_elevations.glb")


if __name__ == "__main__":
    main()

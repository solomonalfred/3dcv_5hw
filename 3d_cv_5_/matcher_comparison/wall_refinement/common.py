"""One calibrated site frame for the 960 × 720 wall reconstruction."""

import json
import sys
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "facade_fix"))
from rebuild import BASE, OUT, EXTERIOR, FILE as PREVIOUS, outside, transform
from build import Scene, SIZE, calibration, holdouts, image, plan, project, ZUP
from room_bounds import clip
from package import read, render, unpack

DEST = OUT / "wall_refinement"
CACHE_ROOT = Path(
    os.environ.get("HOUSE_DETAIL_CACHE", "/tmp/house_matchers/wall_refinement")
)
DEST.mkdir(exist_ok=True)
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
ALIGN = json.loads((OUT / "yellow_facade_alignment.json").read_text())
WALLS = ALIGN["walls"]
RECIPE = json.loads((OUT / "block_selection.json").read_text())["regions"]
ROOMS = plan()
CHECKS = {4, 75, 155}
EXCLUDED = set(holdouts(ROOMS).values()) | CHECKS


def site_points(label, w):
    if label in ALIGN["registration"]:
        return transform(w, ALIGN["registration"][label])
    return w


def trim(label, w, faces):
    if label in EXTERIOR:
        return faces
    f = clip(label, w, faces)
    front, side = outside(w, f, WALLS)
    return f[~(front | side)]


def corrected_row(label, row):
    if label not in ALIGN["registration"]:
        return row
    reg = ALIGN["registration"][label]
    return dict(
        row,
        center=site_points(label, np.asarray(row["center"])),
        basis=np.asarray(reg["rotation"]) @ row["basis"],
    )

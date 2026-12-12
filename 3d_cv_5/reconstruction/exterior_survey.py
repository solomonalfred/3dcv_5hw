"""Recheck the facade control points and the front-door scale in a local SfM model.

Uses the registered entrance component written by local_sfm.py. All picks were
made on 720 px working views. The measurements reported here exclude all
geometry that depends on the relative placement of the disconnected rear walk.
"""

import argparse
from pathlib import Path
import numpy as np
from survey import Survey


# Outer jambs beside the fixed leaf and threshold, below the glazed transom.
ENTRANCE = {
    12: [(240, 424), (344, 426), (240, 253), (345, 250)],
    15: [(311, 416), (439, 420), (309, 209), (443, 201)],
    18: [(105, 475), (265, 463), (85, 209), (248, 204)],
    21: [(265, 510), (479, 519), (247, 177), (468, 145)],
}
CHECK = {
    16: [(267, 462), (405, 459), (260, 245), (400, 236)],
    20: [(142, 483), (326, 473), (112, 166), (311, 155)],
}


def estimate(cameras):
    s = Survey(cameras)
    picks = [
        (n, True, np.asarray(p) * 4 / 3) for n, p in ENTRANCE.items() if n in s.index
    ]
    if len(picks) < 2:
        raise ValueError(
            "The selected component needs at least two of frames 12, 15, 18 and 21."
        )
    scale, R, t = s.frame(picks, (-0.63, 0.0, 0.0), (1, 0), 2.1)

    def coords(raw):
        return scale * np.asarray(raw) @ R.T + t

    def corners(frame):
        i = s.index[frame]
        w, h = s.data["wh"][i]
        # The mesh frame puts the jambs on the threshold plane at y=0.
        model = np.array(
            [[-0.63, 0, 0], [0.63, 0, 0], [-0.63, 0, 2.10], [0.63, 0, 2.10]]
        )
        pixels, _ = s.project(frame, (model - t) @ R / scale)
        return np.column_stack([h - pixels[:, 1], pixels[:, 0]]) * 720 / w

    errs = []
    for n, truth in CHECK.items():
        if n in s.index:
            errs.extend(np.linalg.norm(corners(n) - truth, axis=1))
    return s, coords, errs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "component",
        type=Path,
        help="cameras.npz for a registered entrance reconstruction",
    )
    args = cli.parse_args()
    s, coords, errors = estimate(args.component)
    if errors:
        print(
            f"Held-out jamb check, frames 16 and 20: median {np.median(errors):.2f} px, max {max(errors):.2f} px on the 720 px long edge ({len(errors)} corners)."
        )
    for name, observations in {
        "West entrance corner at paving": {24: (167, 506), 30: (192, 546)},
        "West street wing, toe of drainpipe": {
            24: (105, 407),
            30: (105, 411),
            36: (374, 521),
        },
        "Outer step, left nosing": {12: (56, 490), 15: (94, 504), 16: (20, 578)},
    }.items():
        p = [
            (n, x * 4 / 3, y * 4 / 3, True)
            for n, (x, y) in observations.items()
            if n in s.index
        ]
        if len(p) >= 2:
            print(name, np.round(coords(s.point(p)), 3))

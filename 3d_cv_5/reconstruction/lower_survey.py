"""Measure the entrance level in a COLMAP component containing interior doorway views.

Usage: python lower_survey.py PATH/TO/cameras.npz
The measured 1.26 m wide opening uses a 2.10 m door leaf as scale reference.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from survey import Survey


# x,y on each upright 540 x 720 photo, from left to right along the three
# horizontal edges: head of transom, head of door leaf, and floor threshold.
ENTRANCE = {
    474: [(190, 203), (248, 207), (191, 232), (248, 234), (196, 332), (245, 332)],
    475: [(226, 220), (284, 222), (225, 247), (282, 251), (225, 347), (281, 348)],
    477: [(139, 157), (208, 155), (142, 190), (209, 190), (152, 306), (215, 304)],
    481: [(403, 198), (486, 193), (401, 233), (485, 231), (399, 369), (479, 369)],
    557: [(262, 50), (377, 49), (263, 113), (376, 110), (272, 318), (378, 307)],
    607: [(337, 89), (460, 88), (337, 152), (458, 148), (337, 359), (447, 353)],
}


def align(survey):
    src = np.array(
        [
            survey.point(
                [
                    (n, p[i][0] * 4 / 3, p[i][1] * 4 / 3, True)
                    for n, p in ENTRANCE.items()
                ]
            )
            for i in range(6)
        ]
    )
    dst = np.array([(x, 0.0, z) for z in (2.74, 2.10, 0.0) for x in (0.63, -0.63)])
    a, b = src.mean(axis=0), dst.mean(axis=0)
    u, sv, v = np.linalg.svd((dst - b).T @ (src - a))
    sign = np.diag([1, 1, np.linalg.det(u @ v)])
    rotation = u @ sign @ v
    scale = np.trace(sign @ np.diag(sv)) / np.sum((src - a) ** 2)
    shift = b - scale * rotation @ a
    cloud = scale * survey.data["xyz"] @ rotation.T + shift
    # Remove the stairs from the candidates for the floor. RANSAC distinguishes
    # points on the marble and room floorboards from nearby furniture.
    select = (
        (cloud[:, 2] > -0.2)
        & (cloud[:, 2] < 0.91)
        & ((cloud[:, 1] > 3.7) | (cloud[:, 0] < 1.55))
    )
    points = cloud[select]
    rng = np.random.default_rng(123)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(3000):
        p, q, r = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(q - p, r - p)
        n /= max(np.linalg.norm(n), 1e-10)
        if abs(n[2]) < 0.97:
            continue
        keep = np.abs(points @ n - p @ n) < 0.025
        if keep.sum() > best.sum():
            best = keep
    floor = points[best]
    floor_center = floor.mean(axis=0)
    up = np.linalg.svd(floor - floor_center, full_matrices=False)[2][-1]
    up *= np.sign(up[2])
    right = np.array([1.0, 0.0, 0.0])
    right -= up * (right @ up)
    right /= np.linalg.norm(right)
    ground = np.array([right, np.cross(up, right), up])
    shift = ground @ shift
    shift[2] -= floor_center @ up
    return scale, ground @ rotation, shift, len(floor)


def floor_pick(survey, alignment, frame, xy):
    scale, rotation, shift, _ = alignment
    c, r = survey.ray(frame, xy[0] * 4 / 3, xy[1] * 4 / 3, True)
    c = scale * rotation @ c + shift
    r = rotation @ r
    return c - r * (c[2] / r[2])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "component", type=Path, help="cameras.npz from solve_cameras.py"
    )
    s = Survey(parser.parse_args().component)
    transform = align(s)
    print(f"Floor plane support: {transform[3]} points")
    for label, n, p in [
        ("Bottom newel", 607, (310, 548)),
        ("First tread", 573, (518, 641)),
        ("Kitchen door east jamb", 323, (79, 571)),
        ("Bedroom door", 323, (330, 503)),
        ("Dining opening south jamb", 347, (461, 444)),
    ]:
        if n in s.index:
            print(label, np.round(floor_pick(s, transform, n, p), 2))

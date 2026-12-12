"""Estimate the recessed north facade from the green bedroom's door and side window."""

from pathlib import Path
import numpy as np
from survey import Survey

# Jamb top left, top right and bottom left as seen from inside the bedroom.
OBS = [
    (832, False, [(414, 229), (510, 234), (414, 472)]),
    (833, False, [(389, 269), (485, 272), (395, 508)]),
    (837, True, [(254, 204), (380, 212), (272, 528)]),
    (838, True, [(175, 201), (318, 213), (203, 571)]),
    (840, True, [(113, 124), (310, 163), (144, 650)]),
    (841, True, [(84, 65), (330, 117), (141, 715)]),
]


def measure(model):
    s = Survey(model)
    top, right, bottom = [
        s.point([(n, *points[j], portrait) for n, portrait, points in OBS])
        for j in range(3)
    ]
    z = top - bottom
    scale = 2.13 / np.linalg.norm(z)
    z /= np.linalg.norm(z)
    h = right - top
    h -= z * (z @ h)
    h /= np.linalg.norm(h)
    rotate = np.stack([np.cross(z, h), -h, z], axis=1)
    anchor = np.array([-1.72, 6.30, 3.43])
    for n, picks in [(832, [(59, 505), (146, 454)]), (833, [(55, 550), (162, 482)])]:
        for x, y in picks:
            center, ray = s.ray(n, x, y, False)
            c = (center - bottom) @ rotate * scale + anchor
            r = ray @ rotate
            # The sill is partly hidden by the casement. Report sensitivity to
            # two plausible sill heights instead of treating it as an exact ruler.
            intercepts = [c + r * (height - c[2]) / r[2] for height in (4.13, 4.23)]
            print(
                n, (x, y), "north wall Y (m)", np.round(np.array(intercepts)[:, 1], 2)
            )


if __name__ == "__main__":
    import sys

    measure(Path(sys.argv[1]))

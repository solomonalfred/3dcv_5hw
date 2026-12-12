"""Fit planar mirror frames from observations in raw 320 by 240 images."""

import numpy as np
from survey import Survey

# Corners follow the same physical order in every view of each frame.
PICKS = [
    {
        339: [(96, 142), (153, 141), (159, 187), (89, 193)],
        340: [(104, 123), (159, 122), (164, 164), (100, 168)],
        341: [(108, 126), (160, 129), (164, 167), (101, 167)],
        342: [(149, 120), (198, 121), (202, 158), (145, 159)],
        343: [(129, 169), (182, 169), (188, 211), (124, 215)],
    },
    {
        836: [(66, 51), (131, 52), (131, 89), (75, 90)],
        837: [(55, 8), (133, 14), (132, 61), (68, 60)],
        838: [(54, 8), (138, 15), (137, 71), (68, 70)],
        839: [(27, 8), (135, 5), (138, 80), (53, 87)],
    },
    {
        874: [(124, 48), (208, 44), (213, 115), (119, 119)],
        875: [(97, 68), (181, 69), (194, 140), (91, 143)],
        876: [(65, 111), (156, 108), (170, 186), (55, 194)],
    },
]


def fit_mirrors(path):
    survey = Survey(path)
    planes = []
    for group in PICKS:
        corners = np.array(
            [
                survey.point(
                    [
                        (n, 3 * quad[k][0], 3 * quad[k][1], False)
                        for n, quad in group.items()
                    ]
                )
                for k in range(4)
            ]
        )
        center = corners.mean(axis=0)
        normal = np.linalg.svd(corners - center)[2][-1]
        corners -= np.outer((corners - center) @ normal, normal)
        residuals = []
        for n, quad in group.items():
            uv, _ = survey.project(n, corners)
            width = survey.data["wh"][survey.index[n], 0]
            residuals.extend(np.linalg.norm(uv * 320 / width - quad, axis=1))
        planes.append((min(group), corners, np.median(residuals)))
    return planes

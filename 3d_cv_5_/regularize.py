"""Four-path semi-global matching over the plane-sweep cost volume."""

import numpy as np


def semi_global(cost, intensity):
    # The last axis indexes depths. Normalizing each path keeps penalties bounded.
    total = np.zeros_like(cost)
    for axis in (0, 1):
        block = cost.swapaxes(0, axis)
        guide = intensity.swapaxes(0, axis)
        result = total.swapaxes(0, axis)
        for step in (1, -1):
            start = 0 if step == 1 else len(block) - 1
            prev = block[start].copy()
            result[start] += prev
            for k in range(start + step, len(block) if step == 1 else -1, step):
                prev -= prev.min(axis=1, keepdims=True)
                jump = (2.5 + 13.0 / (1 + abs(guide[k] - guide[k - step]) / 8))[:, None]
                path = np.minimum(prev, jump)
                path[:, 1:] = np.minimum(path[:, 1:], prev[:, :-1] + 1.1)
                path[:, :-1] = np.minimum(path[:, :-1], prev[:, 1:] + 1.1)
                prev = path + block[k]
                result[k] += prev
    return total

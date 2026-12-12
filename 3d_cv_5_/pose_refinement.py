"""Small smooth camera-trajectory corrections from architectural tie points."""

from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from registration import base_from_source, plane_landmarks, projection
from reconstruct import data, survey
from wall_controls import SIDE, WING, BAY, LEFT_BAY, raw
from upper_survey import OBS, LANDMARKS
from lower_survey import ENTRANCE


def upright(points, portrait):
    a = np.array(points, float)
    return np.column_stack([a[:, 1], 720 - a[:, 0]]) if portrait else a


def observations():
    groups = []
    for panels in [[(76, SIDE)], [(154, WING), (157, BAY), (157, LEFT_BAY)]]:
        rows = []
        for ref, panel in panels:
            pts = plane_landmarks(ref, panel, {n: p for n, (_, p) in panel.items()})
            r, t, s = base_from_source(ref)
            for n, (portrait, picks) in panel.items():
                rows.append((n, s * pts @ r.T + t, raw(picks, portrait)))
        groups.append(rows)
    groups.append(
        [
            (
                n,
                np.array([LANDMARKS[k] for k in picks]),
                upright(list(picks.values()), p),
            )
            for n, (p, picks) in OBS.items()
        ]
    )
    door = np.array([(x, 0.0, z) for z in (2.74, 2.1, 0.0) for x in (0.63, -0.63)])
    groups.append(
        [
            (n, door, upright(np.array(picks) * 4 / 3, True))
            for n, picks in ENTRANCE.items()
        ]
    )
    from room_alignment import GREEN_OBSERVATIONS, peach_obs

    for label, obs in [("g", GREEN_OBSERVATIONS), ("p", peach_obs)]:
        left = np.array(LANDMARKS[label + "R"])
        right = np.array(LANDMARKS[label + "L"])
        points = np.array([left, right, [left[0], left[1], 3.43]])
        groups.append([(n, points, upright(xy, p)) for n, p, xy in obs])
    return groups


def weights(n, frames):
    return np.maximum(0, 1 - np.abs(frames - n) / 5)


@lru_cache(1)
def fits():
    models = []
    for rows in observations():
        held = next(
            (f for f in (698, 833, 879) if any(n == f for n, _, _ in rows)), None
        )
        frames = np.unique([n for n, _, _ in rows if n != held])
        center = np.mean(np.concatenate([p for _, p, _ in rows]), axis=0)

        def errors(params, test):
            states = params.reshape(-1, 6)
            values = []
            for n, points, picks in rows:
                if held is not None and (n == held) != test:
                    continue
                w = weights(n, frames)
                state = w @ states / max(1.0, w.sum())
                delta = Rotation.from_rotvec(state[:3]).as_matrix()
                r, t, s = base_from_source(n)
                local = ((points - center - state[3:]) @ delta + center - t) @ r / s
                xy, _ = projection(n, local)
                mask = np.arange(len(points)) % 4 == 2
                values.extend(
                    xy - picks
                    if held is not None
                    else (xy - picks)[mask if test else ~mask]
                )
            return np.array(values)

        def residual(params):
            states = params.reshape(-1, 6)
            return np.r_[
                errors(params, False).ravel(),
                (states / np.array([0.012] * 3 + [0.05] * 3)).ravel(),
            ]

        start = np.zeros(6 * len(frames))
        result = least_squares(residual, start, loss="soft_l1", f_scale=2, max_nfev=35)
        before, after = [
            np.median(np.linalg.norm(errors(v, True), axis=1))
            for v in (start, result.x)
        ]
        print(
            "Camera controls",
            frames.tolist(),
            "reserved corners",
            round(before, 2),
            round(after, 2),
            flush=True,
        )
        if after < before:
            models.append((frames, center, result.x.reshape(-1, 6)))
    return models


@lru_cache(1000)
def positional_correction(n):
    for frames, center, states in fits():
        w = weights(n, frames)
        if w.max() > 0 and data["source"][survey.index[n]] in {
            data["source"][survey.index[int(f)]] for f in frames[w > 0]
        }:
            delta = w @ states / max(1.0, w.sum())
            rot = Rotation.from_rotvec(delta[:3]).as_matrix()
            return rot, center + delta[3:] - rot @ center
    return np.eye(3), np.zeros(3)


@lru_cache(1)
def roll_fits():
    from level import BATH
    from reconstruct import rt
    from wall_controls import rays
    from scipy.optimize import minimize_scalar

    accepted = []
    for panels in ([SIDE], [WING, BAY, LEFT_BAY], [BATH]):
        rows = {}
        for panel in panels:
            for n, (portrait, points) in panel.items():
                i = survey.index[n]
                r, _, _ = base_from_source(n)
                basis = r @ rt[i, :, :3].T
                dirs = rays(n, points, portrait) @ basis.T
                normals = np.cross(dirs[:2], dirs[2:4])
                normals /= np.linalg.norm(normals, axis=1)[:, None]
                rows.setdefault(n, []).append((basis[:, 2], normals))
        angles = {}
        old = []
        new = []
        for n, lines in rows.items():

            def error(angle, side):
                return np.array(
                    [
                        (Rotation.from_rotvec(axis * angle).apply(normals[side]))[2]
                        for axis, normals in lines
                    ]
                )

            a = minimize_scalar(
                lambda v: sum(error(v, 0) ** 2) + 0.1 * v * v,
                bounds=(-0.035, 0.035),
                method="bounded",
            ).x
            angles[n] = a
            old.extend(abs(error(0, 1)))
            new.extend(abs(error(a, 1)))
        before, after = np.rad2deg(np.arcsin([np.median(old), np.median(new)]))
        print(
            "Vertical check",
            sorted(rows),
            round(before, 3),
            round(after, 3),
            flush=True,
        )
        if after < before:
            frames = np.array(sorted(rows))
            accepted.append((frames, np.array([angles[n] for n in frames])))
    return accepted


@lru_cache(1000)
def correction(n):
    from reconstruct import rt

    r, t = positional_correction(n)
    i = survey.index[n]
    for frames, angles in roll_fits():
        w = weights(n, frames)
        if w.max() == 0 or not any(
            data["source"][survey.index[int(f)]] == data["source"][i]
            for f in frames[w > 0]
        ):
            continue
        # Interpolate between measured rolls, preserving each measured frame.
        angle = np.interp(n, frames, angles) * w.max()
        base, offset, scale = base_from_source(n)
        axis = r @ base @ rt[i, 2, :3]
        center = r @ (scale * base @ data["centers"][i] + offset) + t
        roll = Rotation.from_rotvec(angle * axis).as_matrix()
        return roll @ r, roll @ t + center - roll @ center
    return r, t

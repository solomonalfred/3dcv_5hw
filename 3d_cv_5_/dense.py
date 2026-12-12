"""Plane-sweep MVS followed by cross-view depth consistency and voxel fusion."""

import cv2 as cv
import numpy as np
from functools import lru_cache
from reconstruct import HERE, data, frame, rt, number, save, visible, upper, planes
from surface import patches, glb
from regularize import semi_global
from facade import plane_patches
from wall_controls import measured_panels
from outline import crop_mesh, keep_house
from room_alignment import transform_for
from pathlib import Path

W, H = 384, 288
y, x = np.indices((H, W), dtype=np.float32)


@lru_cache(40)
def view(i):
    K = data["K"][i].copy()
    K[:2] *= W / data["wh"][i, 0]
    dist = np.array([data["k1"][i], 0, 0, 0.0])
    img = cv.resize(frame(i)[0], (W, H), interpolation=cv.INTER_AREA)
    mx, my = cv.initUndistortRectifyMap(K, dist, None, K, (W, H), cv.CV_32FC1)
    img = cv.remap(img, mx, my, cv.INTER_LINEAR)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float32)
    # Local brightness normalization for automatic exposure changes.
    gray = gray - 0.75 * cv.GaussianBlur(gray, (0, 0), 4)
    valid = (mx >= 1) & (my >= 1) & (mx < W - 1) & (my < H - 1)
    pixels = np.stack([mx, my], axis=-1).reshape(-1, 1, 2) * 960 / W
    valid &= visible(i, pixels).reshape(H, W)
    return K, img, gray, valid


def neighbors(i, ids):
    candidates = ids[(np.abs(number[ids] - number[i]) <= 15) & (ids != i)]
    scores = []
    for j in candidates:
        rel = rt[j, :, :3] @ rt[i, :, :3].T
        angle = np.degrees(np.arccos(np.clip((rel.trace() - 1) / 2, -1, 1)))
        dist = np.linalg.norm(data["centers"][j] - data["centers"][i])
        if angle < 38 and dist > 0.025:
            scores.append((angle * 0.05 + abs(np.log(dist / 0.45)), j))
    return [j for _, j in sorted(scores)[:3]]


def estimate(i, js, depths):
    K, img, gray, valid = view(i)
    volume = []
    best = []
    ref_inv = np.linalg.inv(K)
    for j in js:
        Kj, _, g, mask = view(j)
        R = rt[j, :, :3] @ rt[i, :, :3].T
        t = rt[j, :, 3] - R @ rt[i, :, 3]
        best.append((Kj @ R @ ref_inv, Kj @ t, g, mask.astype(np.uint8)))
    for z in depths:
        costs = []
        for hom, delta, g, mask in best:
            M = hom.copy()
            M[:, 2] += delta / z
            flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            warped = cv.warpPerspective(g, M, (W, H), flags=flags)
            ok = cv.warpPerspective(
                mask, M, (W, H), flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP
            )
            err = cv.boxFilter(np.minimum(np.abs(gray - warped), 30), (-1), (5, 5))
            err[ok == 0] = 100
            costs.append(err)
        cost = np.sort(costs, axis=0)[:2].mean(axis=0)
        volume.append(cost)
    costs = np.stack(volume, axis=-1)
    total = semi_global(costs, cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype(np.float32))
    idx = np.argmin(total, axis=-1)
    rows, cols = np.indices(idx.shape)
    score = costs[rows, cols, idx]
    center = total[rows, cols, idx]
    left = total[rows, cols, np.maximum(idx - 1, 0)]
    right = total[rows, cols, np.minimum(idx + 1, len(depths) - 1)]
    offset = np.clip(
        (left - right) / (2 * np.maximum(left + right - 2 * center, 1e-4)), -0.5, 0.5
    )
    depth = (depths[idx] * (depths[1] / depths[0]) ** offset).astype(np.float32)
    depth[(score > 13) | ~valid | (idx == 0) | (idx == len(depths) - 1)] = 0
    return depth


def fuse(i, js, maps):
    K, img, _, _ = view(i)
    z = maps[i]
    cam = np.stack(
        [(x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z], axis=-1
    )
    xyz = (cam - rt[i, :, 3]) @ rt[i, :, :3]
    votes = np.zeros_like(z, np.uint8)
    contradictions = np.zeros_like(votes)
    corrections = np.zeros_like(z)
    weights = np.ones_like(z)
    for j in js:
        if j not in maps:
            continue
        target = xyz @ rt[j, :, :3].T + rt[j, :, 3]
        tz = target[:, :, 2]
        Kj = view(j)[0]
        safe = np.maximum(0.001, tz)
        u = (Kj[0, 0] * target[:, :, 0] / safe + Kj[0, 2]).astype(np.float32)
        v = (Kj[1, 1] * target[:, :, 1] / safe + Kj[1, 2]).astype(np.float32)
        d = cv.remap(maps[j], u, v, cv.INTER_NEAREST)
        other = cv.remap(view(j)[1], u, v, cv.INTER_LINEAR)
        color_error = np.abs(other.astype(np.int16) - img).mean(axis=2)
        rel = rt[j, :, :3] @ rt[i, :, :3].T
        offset = rt[j, :, 3] - rel @ rt[i, :, 3]
        ratio = d / safe
        back = cam * ratio[:, :, None] + (ratio - 1)[:, :, None] * (offset @ rel)
        back_z = np.maximum(back[:, :, 2], 0.001)
        du = K[0, 0] * back[:, :, 0] / back_z + K[0, 2] - x
        dv = K[1, 1] * back[:, :, 1] / back_z + K[1, 2] - y
        agrees = (
            (d > 0)
            & (np.abs(d - tz) < 0.04 * tz)
            & (color_error < 25)
            & (du * du + dv * dv < 1.5**2)
        )
        votes += agrees
        # A change in reference depth moves the point along its calibrated ray.
        slope = (tz - offset[2]) / np.maximum(z, 1e-6)
        delta = np.divide(
            d - tz, slope, out=np.zeros_like(z), where=np.abs(slope) > 0.25
        )
        weight = agrees * np.maximum(0, 1 - color_error / 25)
        corrections += weight * np.clip(delta, -0.03 * z, 0.03 * z)
        weights += weight
        contradictions += (tz > 0) & (d > 1.10 * tz) & (color_error > 25)
    keep = (votes > 0) & (z > 0) & (votes >= contradictions)
    count, labels, stats, _ = cv.connectedComponentsWithStats(keep.astype(np.uint8), 8)
    keep &= stats[labels, cv.CC_STAT_AREA] >= 24
    refined = z + corrections / weights
    cam *= np.divide(refined, z, out=np.ones_like(z), where=z > 0)[:, :, None]
    xyz = (cam - rt[i, :, 3]) @ rt[i, :, :3]
    return (
        xyz[keep][::2],
        img[keep][::2, ::-1],
        patches(xyz, img[:, :, ::-1], keep, refined),
    )


def build(cache):
    combined = []
    main_mesh = []
    bath_mesh = []
    for group in ["mesh", "upper_storey_0", "facades_1"]:
        ids = np.flatnonzero(data["component"] == group)
        links = {i: neighbors(i, ids) for i in ids}
        # Upper-storey depths are expressed in the local SfM scale.
        unit = upper[2] if group == "upper_storey_0" else 1.0
        depths = np.geomspace(0.55 * unit, 24 * unit, 64)
        maps = {}
        for i in ids[::2]:
            if len(links[i]) >= 2 and number[i] not in {10, 497, 698, 156}:
                target = cache / f"{i}.npy"
                if not target.exists():
                    partial = cache / f"{i}.partial.npy"
                    np.save(partial, estimate(i, links[i], depths))
                    partial.replace(target)
                maps[i] = np.load(target, mmap_mode="r")
        chunks = []
        mesh = []
        for i in maps:
            js = sorted(
                (j for j in maps if j != i and abs(number[i] - number[j]) <= 10),
                key=lambda j: abs(number[i] - number[j]),
            )[:5]
            # Revisited viewpoints can reveal free space that adjacent frames miss.
            direction = rt[i, 2, :3]
            extra = [
                j
                for j in maps
                if j != i
                and j not in js
                and abs(number[j] - number[i]) < 60
                and direction @ rt[j, 2, :3] > 0.65
            ]
            extra.sort(
                key=lambda j: np.linalg.norm(data["centers"][j] - data["centers"][i])
            )
            js.extend(extra[:5])
            xyz, rgb, patch = fuse(i, js, maps)
            patch = (*patch, int(number[i]))
            if group == "upper_storey_0" and 952 <= number[i] <= 969:
                bath_mesh.append(patch)
                continue
            if group == "upper_storey_0":
                R, t, scale = transform_for(number[i])
                xyz = (xyz - t) @ R / scale
                patch = ((patch[0] - t) @ R / scale, *patch[1:])
            mesh.append(patch)
            chunks.append((xyz, rgb))
        print(group, len(maps), sum(len(p) for p, _ in chunks), flush=True)
        if group != "facades_1":
            combined.extend(chunks)
            main_mesh.extend(mesh)
        else:
            save(HERE / "facade_local.ply", chunks, 0.018)
            mesh.extend(plane_patches(group, HERE / "facade_local.ply"))
            measured = measured_panels(group)
            mesh.extend(measured)
            glb(HERE / "facade_local.glb", crop_mesh(mesh), [])
            building = []
            for xyz, rgb in chunks:
                keep = keep_house(xyz)
                building.append((xyz[keep], rgb[keep]))
            from level import vertical, rotation_to_up

            levelling = rotation_to_up(
                vertical("facade_local")[0], np.array([0.0, 0.0, 1.0])
            )
            save(
                HERE / "facade_local.ply",
                [(p @ levelling.T, c) for p, c in building],
                0.018,
            )
    mirrors = []
    for n, corners, _ in planes:
        if n > 600:
            R, t, scale = transform_for(n)
            corners = (corners - t) @ R / scale
        mirrors.append(corners)
    if bath_mesh:
        glb(HERE / "bathroom_local.glb", bath_mesh, [])
    save(HERE / "house.ply", combined, 0.025)
    main_mesh.extend(plane_patches("mesh", HERE / "house.ply"))
    main_mesh.extend(plane_patches("upper_storey_0", HERE / "house.ply"))
    main_mesh.extend(measured_panels("mesh"))
    glb(HERE / "house.glb", main_mesh, mirrors)
    from unify import assemble

    assemble(HERE, HERE / "house.glb")


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as cache:
        build(Path(cache))

"""Multi-view stereo, multibaseline consensus and forward-backward verification."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np
from polar import applicable, polar_stereo


@dataclass
class View:
    name: str
    R: np.ndarray
    center: np.ndarray
    K: np.ndarray
    image: np.ndarray
    valid: np.ndarray
    ids: np.ndarray
    points: np.ndarray

    def metadata(self):
        h, w = self.image.shape[:2]
        return dict(
            name=self.name,
            width=w,
            height=h,
            K=self.K.tolist(),
            R=self.R.tolist(),
            center=self.center.tolist(),
        )


def read_image(path):
    frame = cv.imdecode(
        np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
    )
    if frame is None:
        raise ValueError(f"Image is unreadable: {path}")
    return frame


def calibrated_views(model, records, images, work, max_side):
    """Undistort images, convert COLMAP corner coordinates to OpenCV pixel centers."""
    work.mkdir(parents=True, exist_ok=True)
    by_name = {r["file"]: r for r in records}
    cameras = sorted((model.image(i) for i in model.reg_image_ids()), key=lambda c: c.name)
    views = []
    for i, photo in enumerate(cameras):
        camera = model.camera(photo.camera_id)
        raster = read_image(images / photo.name)
        h, w = raster.shape[:2]
        if (w, h) != (camera.width, camera.height):
            raise ValueError(f"Photo dimensions differ from calibration for {photo.name}")
        if camera.model_name != "SIMPLE_RADIAL":
            raise ValueError(f"Unsupported sparse camera model {camera.model_name}")
        scale = min(1.0, max_side / max(w, h))
        size = (round(scale * w), round(scale * h))
        K0 = camera.calibration_matrix().copy()
        K0[:2, 2] -= 0.5
        K = K0.copy()
        # Pixel centers transform with an additional half-pixel translation.
        ratio = np.array(size) / (w, h)
        K[:2] *= ratio[:, None]
        K[:2, 2] += (ratio - 1) * 0.5
        opts = (K0, np.array([camera.params[3], 0.0, 0.0, 0.0]), None, K, size, cv.CV_32FC1)
        map_x, map_y = cv.initUndistortRectifyMap(*opts)
        valid = (map_x >= 0) & (map_x < w - 1) & (map_y >= 0) & (map_y < h - 1)
        if scale < 0.8:
            sigma = 0.45 / scale
            raster = cv.GaussianBlur(raster, (0, 0), sigma)
        frame = cv.remap(raster, map_x, map_y, cv.INTER_LINEAR)
        file = work / f"{i:06d}.npy"
        np.save(file, frame)
        ids = np.array([p.point3D_id for p in photo.points2D if p.has_point3D()], dtype=np.int64)
        ids = np.unique(ids)
        points = np.array([model.point3D(int(pid)).xyz for pid in ids], dtype=np.float64).reshape(
            -1, 3
        )
        views.append(
            View(
                by_name[photo.name]["name"],
                photo.cam_from_world().rotation.matrix(),
                photo.projection_center(),
                K,
                np.load(file, mmap_mode="r"),
                valid,
                ids,
                points,
            )
        )
    return views


def select_pairs(views, neighbors):
    """Choose co-visible pairs with useful parallax; avoid pure rotation and epipoles."""
    by_point = defaultdict(list)
    for i, view in enumerate(views):
        for pid in view.ids:
            by_point[int(pid)].append(i)
    candidates = defaultdict(list)
    for i, a in enumerate(views):
        overlap = defaultdict(int)
        for pid in a.ids:
            for j in by_point[int(pid)]:
                if i < j:
                    overlap[j] += 1
        for j, count in overlap.items():
            b = views[j]
            if count < 12:
                continue
            axis = a.R[2] + b.R[2]
            alignment = a.R[2] @ b.R[2]
            if alignment < 0.22:
                continue
            baseline = b.center - a.center
            length = np.linalg.norm(baseline)
            if length < 1e-8:
                continue
            lateral = np.linalg.norm(np.cross(axis, baseline)) / (np.linalg.norm(axis) * length)
            axial = applicable(a, b)
            if lateral < 0.36 and not axial:
                continue
            _, indices, _ = np.intersect1d(a.ids, b.ids, assume_unique=True, return_indices=True)
            xyz = a.points[indices]
            ra, rb = xyz - a.center, xyz - b.center
            cosine = np.einsum("ij,ij->i", ra, rb) / np.maximum(
                1e-8, np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1)
            )
            angle = np.degrees(np.median(np.arccos(np.clip(cosine, -1.0, 1.0))))
            if not 0.65 < angle < 42:
                continue
            score = (
                count**0.58
                * (alignment + 0.15)
                * (0.85 if axial else lateral) ** 0.7
                * math.exp(-0.6 * abs(math.log(angle / 7.5)))
            )
            candidates[i].append((score, j))
            candidates[j].append((score, i))
    links = set()
    for i, rows in candidates.items():
        for _, j in sorted(rows, reverse=True)[:neighbors]:
            links.add(tuple(sorted((i, j))))
    return sorted(links)


def rectification(a, b):
    """Shared pinhole planes with horizontal baseline, sized from the common tracks."""
    _, hits, _ = np.intersect1d(a.ids, b.ids, assume_unique=True, return_indices=True)
    points = a.points[hits]
    baseline = b.center - a.center
    length = np.linalg.norm(baseline)
    x = baseline / length
    y = np.cross(a.R[2] + b.R[2], x)
    y /= np.linalg.norm(y)
    rot = np.stack((x, y, np.cross(x, y)))
    ref = (points - a.center) @ rot.T
    ref = ref[ref[:, 2] > 1e-7]
    if len(ref) < 10:
        return None
    depth = ref[:, 2]
    left = ref[:, :2] / depth[:, None]
    right = left.copy()
    right[:, 0] -= length / depth
    limits = np.percentile(np.concatenate([left, right]), [0.7, 99.3], axis=0)
    span = np.maximum(limits[1] - limits[0], 0.05)
    # Invisible corners must not force a huge rectified canvas for forward motion.
    max_dim = max(*a.image.shape[:2], *b.image.shape[:2])
    f0 = min(a.K[0, 0], b.K[0, 0])
    focal = min(f0, 1.14 * max_dim / max(span))
    if focal < 0.29 * f0:
        return None
    size = np.ceil(np.clip((span * 1.14 + 0.07) * focal, max_dim * 0.47, max_dim * 1.27) / 8) * 8
    width, height = (int(t) for t in size)
    cx, cy = size * 0.5 - focal * limits.mean(axis=0)
    projection = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]])
    low, high = np.percentile(length * focal / depth, [0.5, 99.5])
    start = max(0, math.floor(low * 0.62) - 3)
    end = min(start + max(64, int(width * 0.48)), math.ceil(high * 1.23) + 4)
    num = max(16, 16 * math.ceil((end - start) / 16))
    if start + num + 12 >= width or high < 1.5:
        return None
    ha, hb = [projection @ rot @ v.R.T @ np.linalg.inv(v.K) for v in (a, b)]
    return ha, hb, (width, height), length * focal, start, num


def stereo_pair(a, b):
    if applicable(a, b):
        return polar_stereo(a, b)
    transform = rectification(a, b)
    if transform is None:
        return None
    ha, hb, size, bf, start, num = transform

    def warp(view, H):
        gray = cv.cvtColor(view.image, cv.COLOR_BGR2GRAY)
        gray = cv.warpPerspective(gray, H, size)
        mask = cv.warpPerspective(view.valid.astype(np.uint8), H, size, flags=cv.INTER_NEAREST)
        mask = cv.erode(
            mask, np.ones((7, 7), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0
        )
        return cv.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(gray), mask

    l, mask_l = warp(a, ha)
    r, mask_r = warp(b, hb)

    def match(one, two, offset):
        matcher = cv.StereoSGBM_create(
            minDisparity=offset,
            numDisparities=num,
            blockSize=5,
            P1=8 * 25,
            P2=32 * 25,
            preFilterCap=31,
            disp12MaxDiff=1,
            uniquenessRatio=7,
            speckleWindowSize=55,
            speckleRange=2,
            mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        # Pad the search margin so a valid match survives near the image border.
        edge = num + start + 4
        pad = (0, 0, edge, 0) if offset >= 0 else (0, 0, 0, edge)
        p = cv.copyMakeBorder(one, *pad, cv.BORDER_REPLICATE)
        q = cv.copyMakeBorder(two, *pad, cv.BORDER_REPLICATE)
        return matcher.compute(p, q)[:, pad[2] : pad[2] + size[0]].astype(np.float32) / 16.0

    forward = match(l, r, start)
    reverse = match(r, l, -start - num + 1)
    yy, xx = np.indices(l.shape, dtype=np.float32)

    def convert(view, H, disp, other, valid, src_mask, direction):
        u = xx - disp
        other_d = cv.remap(other, u, yy, cv.INTER_LINEAR)
        opposite_ok = cv.remap(src_mask, u, yy, cv.INTER_NEAREST)
        d = disp * direction
        ok = (
            (valid > 0)
            & (opposite_ok > 0)
            & (d >= max(1.0, start))
            & (d <= start + num - 1)
            & (np.abs(disp + other_d) < 1.05)
        )
        # Filter long surfaces crossing depth discontinuities before triangulation.
        filtered = cv.medianBlur(d, 3)
        ok &= np.abs(filtered - d) < np.maximum(1.0, d * 0.018)
        h, w = view.image.shape[:2]
        clean = np.where(ok, d, 0).astype(np.float32)
        native = cv.warpPerspective(clean, H, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
        confidence = cv.warpPerspective(
            ok.astype(np.float32), H, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        # H maps native pixels into rectified pixels, H[2] gives Z_rect / Z_native.
        scale = (
            H[2, 0] * np.arange(w, dtype=np.float32)[None, :]
            + H[2, 1] * np.arange(h, dtype=np.float32)[:, None]
            + H[2, 2]
        )
        mask = (confidence > 0.995) & (native > 0) & (scale > 0.08) & view.valid
        depth = np.zeros((h, w), dtype=np.float32)
        np.divide(bf, native * scale, out=depth, where=mask)
        return depth

    return (
        convert(a, ha, forward, reverse, mask_l, mask_r, 1),
        convert(b, hb, reverse, forward, mask_r, mask_l, -1),
    )


def consensus(proposals, tolerance):
    """Compute a local mode in relative depth, without interpolating between surfaces."""
    if len(proposals) == 1:
        return proposals[0].copy()
    output = np.zeros_like(proposals[0])
    for y in range(0, len(output), 96):
        z = np.stack([m[y : y + 96] for m in proposals])
        best = np.zeros(z.shape[1:], np.float32)
        strength = np.zeros_like(best)
        for candidate in z:
            score = np.zeros_like(best)
            total = np.zeros_like(best)
            for estimate in z:
                weight = np.maximum(
                    0.0,
                    1.0 - np.abs(estimate - candidate) / np.maximum(candidate * tolerance, 1e-7),
                )
                score += weight
                total += weight * estimate
            replace = (candidate > 0) & (score > strength)
            best[replace] = total[replace] / score[replace]
            strength[replace] = score[replace]
        output[y : y + 96] = best
    return output


def verify(reference, other_views, depth, other_depths, min_sources, tolerance, cycle):
    """Reproject into independent Z maps; reject occlusion, disagreement and cycle drift."""
    result = np.zeros_like(depth)
    h, w = depth.shape
    inv_k = np.linalg.inv(reference.K)
    for start in range(0, h, 96):
        rows, cols = np.nonzero(depth[start : start + 96])
        rows += start
        z = depth[rows, cols]
        if not len(z):
            continue
        coords = np.stack((cols, rows, np.ones_like(cols)), axis=0).astype(np.float32)
        rays = (inv_k @ coords).astype(np.float32)
        xyz = rays * z
        count = np.zeros(len(z), np.int16)
        weighted = z.copy()
        for other, other_z in zip(other_views, other_depths):
            R = (other.R @ reference.R.T).astype(np.float32)
            t = (other.R @ (reference.center - other.center)).astype(np.float32)
            pred = R @ xyz + t[:, None]
            proj = other.K.astype(np.float32) @ pred
            uv = proj[:2] / np.maximum(proj[2:3], 1e-8)
            u, v = np.rint(np.clip(uv, -1, max(other_z.shape))).astype(np.int32)
            inside = (
                (pred[2] > 0)
                & (u >= 0)
                & (u < other_z.shape[1])
                & (v >= 0)
                & (v < other_z.shape[0])
            )
            (ids,) = np.nonzero(inside)
            if not len(ids):
                continue
            measured = other_z[v[ids], u[ids]]
            good = np.abs(measured - pred[2, ids]) <= tolerance * pred[2, ids]
            ids, measured = ids[good], measured[good]
            if not len(ids):
                continue
            # Reconstruct the *measured* 3D point in the second camera then return.
            other_ray = np.stack(
                (
                    (u[ids] - other.K[0, 2]) / other.K[0, 0],
                    (v[ids] - other.K[1, 2]) / other.K[1, 1],
                    np.ones(len(ids)),
                )
            ).astype(np.float32)
            back = R.T @ (other_ray * measured - t[:, None])
            image = reference.K.astype(np.float32) @ back
            error = image[:2] / np.maximum(image[2:3], 1e-8) - coords[:2, ids]
            good = (np.square(error).sum(axis=0) < cycle**2) & (
                np.abs(back[2] - z[ids]) < tolerance * z[ids]
            )
            count[ids[good]] += 1
            weighted[ids[good]] += back[2, good]
        keep = count >= min_sources
        result[rows[keep], cols[keep]] = weighted[keep] / (1 + count[keep])
    return result


def estimate_depth(
    views, work, *, neighbors=5, threads=2, min_sources=2, tolerance=0.016, cycle=1.55
):
    work.mkdir(parents=True, exist_ok=True)
    links = select_pairs(views, neighbors)
    if not links:
        raise RuntimeError("No co-visible camera pair with usable parallax.")
    polar_pairs = sum(int(applicable(views[i], views[j])) for i, j in links)
    print(f"Stereo: {len(links)} pairs ({polar_pairs} polar), {len(views)} views", flush=True)
    cv.setNumThreads(1)

    def process(pair):
        i, j = pair
        maps = stereo_pair(views[i], views[j])
        if maps is None:
            return False
        for k, m, depth in ((i, j, maps[0]), (j, i, maps[1])):
            np.save(work / f"pair_{k}_{m}.npy", depth)
        return True

    adjacency = defaultdict(list)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for index, (link, done) in enumerate(zip(links, pool.map(process, links)), 1):
            if done:
                a, b = link
                adjacency[a].append(b)
                adjacency[b].append(a)
            if index % 10 == 0 or index == len(links):
                print(f"  stereo {index}/{len(links)}", flush=True)
    raw = []
    for i, view in enumerate(views):
        files = [work / f"pair_{i}_{j}.npy" for j in adjacency[i]]
        if files:
            z = consensus([np.load(f, mmap_mode="r") for f in files], tolerance * 1.5)
            for f in files:
                f.unlink()
        else:
            z = np.zeros(view.image.shape[:2], np.float32)
        path = work / f"consensus_{i}.npy"
        np.save(path, z)
        raw.append(np.load(path, mmap_mode="r"))
    maps, coverage = [], []
    for i, v in enumerate(views):
        js = adjacency[i]
        required = min(min_sources, len(js))
        verified = verify(
            v,
            [views[j] for j in js],
            raw[i],
            [raw[j] for j in js],
            max(1, required),
            tolerance,
            cycle,
        )
        path = work / f"depth_{i:06d}.npy"
        np.save(path, verified)
        maps.append(np.load(path, mmap_mode="r"))
        coverage.append(
            dict(
                name=v.name,
                corroborating_views=required,
                sources=len(js),
                valid_fraction=float(np.mean(verified > 0)),
                candidate_fraction=float(np.mean(raw[i] > 0)),
            )
        )
    print(
        f"Mean pixel coverage after verification: {np.mean([c['valid_fraction'] for c in coverage]):.1%}",
        flush=True,
    )
    if sum(np.count_nonzero(m) for m in maps) < 200:
        raise RuntimeError(
            "Too few consistent depth samples. Add intermediate viewpoints or more texture."
        )
    return maps, dict(
        pairs=len(links),
        polar_pairs=polar_pairs,
        successful_pairs=sum(map(len, adjacency.values())) // 2,
        per_view=coverage,
    )

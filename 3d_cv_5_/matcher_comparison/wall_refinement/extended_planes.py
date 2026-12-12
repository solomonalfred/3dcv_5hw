"""Grow a plane only beside matched 3-D observations with depth and color support from distinct cameras."""

import json
import sys
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from common import EXTERIOR
from extended_mesh import load_views, allowed, project
from extended_views import JOBS, CACHE
from pack_house import grid_mesh


def seeds(job):
    source = CACHE / job / "mesh"
    ws = []
    normals = []
    ids = []
    for p in sorted(source.glob("verified_*.npz")):
        with np.load(p) as data:
            w = data["w"]
            f = data["f"]
        if not len(f):
            continue
        tri = w[f[::2]]
        nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        lens = np.linalg.norm(nn, axis=1)
        good = lens > 1e-6
        ns = nn[good] / lens[good, None]
        ws.append(tri[good].mean(1))
        normals.append(ns)
        ids.append(np.full(len(ns), int(p.stem.split("_")[-1])))
    return np.vstack(ws), np.vstack(normals), np.concatenate(ids)


def hypotheses(job, w, nn, ids):
    rng = np.random.default_rng(2026)
    parts = []
    inside = JOBS[job][0] not in EXTERIOR
    modes = [("wall", abs(nn[:, 2]) < 0.38, 6)]
    if not inside:
        hi = w[:, 2] > (0.3 if job.startswith("rear") else 3.5)
        modes.append(("slope", hi & (abs(nn[:, 2]) > 0.23), 5))
        modes.append(("ground", (w[:, 2] < 1.4) & (abs(nn[:, 2]) > 0.68), 3))
    for kind, mask, count in modes:
        q = w[mask]
        n = nn[mask]
        frames = ids[mask]
        if len(q) < 100:
            continue
        for _ in range(count):
            if len(q) < 80:
                break
            ix = rng.choice(len(q), min(len(q), 6000), replace=False)
            s = q[ix]
            sn = n[ix]
            best = 0
            for j in rng.choice(len(s), min(220, len(s)), replace=False):
                normal = sn[j].copy()
                if kind == "wall":
                    normal[2] = 0
                normal /= np.linalg.norm(normal)
                close = (abs((s - s[j]) @ normal) < 0.065) & (abs(sn @ normal) > 0.88)
                if close.sum() > best:
                    best = close.sum()
                    chosen = normal.copy()
                    offset = float(s[j] @ normal)
            keep = (abs(q @ chosen - offset) < 0.085) & (abs(n @ chosen) > 0.83)
            if keep.sum() < 65:
                break
            cloud = q[keep]
            dims = 2 if kind == "wall" else 3
            ax = np.linalg.svd(
                cloud[:, :dims] - np.median(cloud[:, :dims], axis=0),
                full_matrices=False,
            )[2][-1]
            normal = np.r_[ax, 0.0] if kind == "wall" else ax
            off = np.median(cloud @ normal)
            keep = (abs(q @ normal - off) < 0.055) & (abs(n @ normal) > 0.84)
            cloud = q[keep]
            if len(cloud) > 65 and len(np.unique(frames[keep])) >= 3:
                parts.append((kind, normal, float(off), cloud.copy()))
            if keep.sum() < 10:
                break
            q, n, frames = q[~keep], n[~keep], frames[~keep]
    return parts


def panel(job, candidate, vs):
    kind, normal, off, cloud = candidate
    u = (
        np.cross([0, 0, 1.0], normal)
        if abs(normal[2]) < 0.9
        else np.cross([1.0, 0, 0], normal)
    )
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    axes = np.stack((u, v))
    xy = cloud @ axes.T
    lo, hi = np.percentile(xy, [0.6, 99.4], axis=0)
    if np.min(hi - lo) < 0.22 or np.prod(hi - lo) < 0.42:
        return
    pitch = 0.03 if JOBS[job][0] not in EXTERIOR else 0.035
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], pitch), np.arange(lo[1], hi[1], pitch))
    coords = np.stack([gx, gy], axis=-1).reshape(-1, 2)
    world = coords @ axes + normal * off
    nearest = cKDTree(xy).query(coords)[0]
    ii = np.flatnonzero(nearest < (0.19 if kind == "wall" else 0.14))
    if len(ii) < 40:
        return
    pts = world[ii]
    cols = []
    weights = []
    close = []
    centers = []
    for n, cam, depth in vs:
        pp, z = project(cam, pts)
        x, y = np.rint(pp).astype("i4").T
        h, k = cam.valid.shape
        inc = abs((pts - cam.center) @ normal) / np.maximum(
            0.05, np.linalg.norm(pts - cam.center, axis=1)
        )
        ok = (
            (z > 0.2)
            & (z < 17)
            & (x > 1)
            & (x < k - 2)
            & (y > 1)
            & (y < h - 2)
            & (inc > 0.31)
        )
        xx = x.clip(0, k - 1)
        yy = y.clip(0, h - 1)
        d = depth[yy, xx]
        ok &= cam.valid[yy, xx] & ((d == 0) | (abs(d - z) < 0.075 + 0.018 * z))
        if JOBS[job][0] not in EXTERIOR:
            ok &= allowed(job, cam, pts)
        if ok.sum() < 10:
            continue
        c = cam.image[yy, xx]
        cols.append(c)
        weights.append(ok * inc / np.maximum(0.5, z) ** 0.6)
        close.append(ok & (d > 0) & (abs(d - z) < 0.045 + 0.012 * z))
        centers.append(cam.center)
    if len(cols) < 3:
        return
    rgb = np.zeros((len(ii), 3), "u1")
    best = np.zeros(len(ii), "f4")
    for i, (c, weight) in enumerate(zip(cols, weights)):
        pos = np.flatnonzero(weight > 0)
        count = np.zeros(len(pos), "i2")
        geom = count.copy()
        for j, o in enumerate(cols):
            if i == j or np.linalg.norm(centers[i] - centers[j]) < 0.17:
                continue
            agrees = (weights[j][pos] > 0) & (
                abs(c[pos].astype("i2") - o[pos]).mean(1) < 19
            )
            count += agrees
            geom += agrees & close[j][pos]
        good = (count >= 2) & (
            (geom + close[i][pos] >= 1) | ((nearest[ii[pos]] < 0.095) & (count >= 3))
        )
        qual = weight[pos] * (1 + 0.12 * count + 0.14 * geom)
        take = good & (qual > best[pos])
        sel = pos[take]
        rgb[sel] = c[sel]
        best[sel] = qual[take]
    valid = np.zeros(len(world), "u1")
    valid[ii] = best > 0
    valid = valid.reshape(gx.shape)
    num, cc, sizes, _ = cv.connectedComponentsWithStats(valid)
    areas = sizes[:, cv.CC_STAT_AREA]
    areas[0] = 0
    valid = areas[cc] >= 24
    if valid.sum() < 40:
        return
    tex = np.zeros((len(world), 3), "u1")
    tex[ii] = rgb
    eye = np.median(centers, axis=0)
    return (
        world.reshape(*gx.shape, 3).astype("f4"),
        valid,
        tex.reshape(*gx.shape, 3),
        eye,
        {
            "kind": kind,
            "cells": int(valid.sum()),
            "pitch": pitch,
            "normal": normal.tolist(),
            "offset": off,
            "seeds": len(cloud),
        },
    )


def run(job):
    root = CACHE / job / "planes"
    root.mkdir(exist_ok=True)
    if (root / "index.json").exists():
        return
    vs = load_views(job)
    w, n, ids = seeds(job)
    parts = hypotheses(job, w, n, ids)
    stats = []
    for i, spec in enumerate(parts):
        part = panel(job, spec, vs)
        if part is None:
            continue
        xyz, good, tex, eye, row = part
        np.savez_compressed(root / f"{i}.npz", w=xyz, good=good, tex=tex, eye=eye)
        stats.append(dict(i=i, **row))
    (root / "index.json").write_text(json.dumps(stats))
    print(job, len(stats), sum(s["cells"] for s in stats), flush=True)


def add(scene, job):
    from extended_export import NAMES

    root = CACHE / job / "planes"
    stats = json.loads((root / "index.json").read_text())
    count = 0
    for s in stats:
        i = s["i"]
        with np.load(root / f"{i}.npz") as d:
            count += grid_mesh(
                scene,
                f"{NAMES[job]} / plane {s['kind']} {i}",
                d["w"],
                d["good"],
                d["tex"],
                d["eye"],
            )
    return count


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, sys.argv[1:]))

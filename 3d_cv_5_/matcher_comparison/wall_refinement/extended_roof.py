"""Triangulate the two visible boundaries of the tiled street roof and texture only the measured band."""

import json
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from common import DEST
from extended_mesh import project
from extended_views import cameras, view, CACHE, OUTDIR
from pack_house import grid_mesh

PARAMS = np.array(
    json.loads((DEST / "geometry_FlexGlue.json").read_text())["roof"]["line_top"]
)


def line(x, p):
    return np.stack((x, p[0] + PARAMS[1] * x, p[1] + PARAMS[3] * x), axis=-1)


def samples(v, x):
    w = line(x, PARAMS[[0, 2]])
    uv, z = project(v, w)
    vec = uv[-1] - uv[0]
    trans = np.array([vec[1], -vec[0]]) / np.linalg.norm(vec)
    levels = np.arange(-7, 21, 0.25)
    pix = uv[None] + levels[:, None, None] * trans
    rgb = cv.remap(v.image, pix.astype("f4"), None, cv.INTER_LINEAR).astype("f4")
    b, g, r = rgb.transpose(2, 0, 1)
    red = ((r - g) > 12) & ((r - b) > 10) & (r > 110) & (g > 75) & (abs(b - g) < 35)
    centre = np.rint(uv).astype("i4")
    ok = (
        (centre[:, 0] > 22)
        & (centre[:, 1] > 22)
        & (centre[:, 0] < 938)
        & (centre[:, 1] < 698)
    )
    rows = []
    for i in np.flatnonzero(ok):
        ranges = np.flatnonzero(
            np.diff(np.r_[False, red[:, i], False].astype("i1"))
        ).reshape(-1, 2)
        candidates = [
            (a, b)
            for a, b in ranges
            if b - a >= 4 and -4 < levels[a] < 5 and 1 < levels[b - 1] < 18
        ]
        if not candidates:
            continue
        lo, hi = max(candidates, key=lambda s: s[1] - s[0])
        if hi + 6 >= len(levels) or lo < 4:
            continue
        top = rgb[hi + 5, i]
        bottom = rgb[lo - 3, i]
        if (
            top.min() < 130
            or top[0] < top[2] - 14
            or bottom.mean() > rgb[lo:hi, i].mean() - 6
        ):
            continue
        rows.append((x[i], uv[i], trans, np.array([levels[lo], levels[hi - 1]])))
    return rows


def build():
    cs = cameras("front_roof", 960)
    frames = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    views = {n: view(n, cs[n], 960) for n in frames}
    xs = np.arange(2.42, 8.2, 0.035)
    obs = {n: samples(v, xs) for n, v in views.items()}
    train = [0, 1, 3, 5, 7, 8]
    held = [2, 4, 6]

    def residual(p, edge, ns):
        out = []
        for n in ns:
            if len(obs[n]) < 4:
                continue
            x, uv, d, targets = map(np.asarray, zip(*obs[n]))
            pp, _ = project(views[n], line(x, p))
            out.extend(np.sum((pp - uv) * d, axis=1) - targets[:, edge])
        return np.array(out)

    edges = []
    checks = []
    for j in range(2):
        result = least_squares(
            lambda p: residual(p, j, train),
            PARAMS[[0, 2]],
            loss="soft_l1",
            f_scale=0.75,
        )
        edges.append(result.x)
        checks.append(
            {
                str(n): float(np.median(abs(residual(result.x, j, [n]))))
                for n in held
                if len(obs[n]) >= 4
            }
        )
    span = edges[1] - edges[0]
    info = dict(
        train=train,
        held=held,
        samples={n: len(o) for n, o in obs.items()},
        edges=[p.tolist() for p in edges],
        section_delta_yz=span.tolist(),
        checks_px=checks,
    )
    high_baseline = [
        n
        for n in train
        if np.linalg.norm(views[n].center - views[0].center) > 0.35 and len(obs[n]) > 4
    ]
    # The upper row needs a second camera position that sees the back boundary;
    # reject fits that turn a sky or branch boundary into a roof plane.
    accepted = bool(
        high_baseline
        and 0.15 < span[0] < 5
        and 0.1 < span[1] < 4
        and max(c.get("6", 100.0) for c in checks) < 2.5
    )
    info["accepted"] = accepted
    if accepted:
        x = np.arange(2.4, 8.21, 0.015)
        u = np.linspace(0.04, 0.96, 100)[:, None, None]
        w = (1 - u) * line(x, edges[0])[None] + u * line(x, edges[1])[None]
        world = w.reshape(-1, 3)
        mask = []
        textures = []
        for n in train:
            cam = views[n]
            uv, z = project(cam, world)
            tex = cv.remap(
                cam.image,
                (uv.reshape(*w.shape[:2], 2)).astype("f4"),
                None,
                cv.INTER_LINEAR,
            )
            b, g, r = tex.astype("i2").transpose(2, 0, 1)
            match = (
                (r > g + 9)
                & (r > b + 8)
                & (r > 110)
                & (abs(g - b) < 35)
                & (z.reshape(w.shape[:2]) > 0)
            )
            if obs[n]:
                goodx = np.array([a[0] for a in obs[n]])
                match &= np.min(abs(x[:, None] - goodx), axis=1)[None, :] < 0.12
            else:
                match[:] = False
            mask.append(match)
            textures.append(tex)
        votes = np.stack(mask)
        far = [train.index(n) for n in high_baseline]
        ok = (votes.sum(0) >= 2) & votes[far].any(0)
        ref = train.index(3)
        tex = textures[ref].copy()
        for i in [0, *far]:
            use = ~mask[ref] & mask[i]
            tex[use] = textures[i][use]
        np.savez_compressed(
            CACHE / "street_tiles.npz",
            w=w.astype("f4"),
            ok=ok,
            tex=tex,
            eye=views[3].center,
        )
        info["area_m2"] = float(
            ok.mean() * (x[-1] - x[0]) * np.linalg.norm(span) * 0.92
        )
    (OUTDIR / "street_tiles.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def add(scene):
    from extended_survey import add as measured

    count = measured(scene)
    if json.loads((OUTDIR / "street_tiles.json").read_text())["accepted"]:
        with np.load(CACHE / "street_tiles.npz") as d:
            count += grid_mesh(
                scene,
                "Roof / triangulated street tiles",
                d["w"],
                d["ok"],
                d["tex"],
                d["eye"],
            )
    return count


if __name__ == "__main__":
    build()

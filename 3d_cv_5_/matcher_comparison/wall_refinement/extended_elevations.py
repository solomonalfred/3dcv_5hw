"""Texture the surveyed upper and rear elevations using independently visible plaster in several photos."""

import json
import cv2 as cv
import numpy as np
from common import WALLS, ZUP, Scene, read
from extended_export import outfile
from extended_views import CACHE, OUTDIR, cameras, view, HELD
from extended_survey import raster, visible
from pack_house import grid_mesh

REFS = {
    "gable": (
        "front_roof",
        {
            3: (
                [(94, 23), (145, 9), (190, 41), (186, 88), (160, 96), (92, 77)],
                [
                    [(137, 15), (151, 18), (150, 41), (136, 37)],
                    [(119, 52), (132, 48), (151, 52), (159, 65), (155, 91), (119, 89)],
                ],
            ),
            0: (
                [(82, 93), (129, 72), (175, 93), (176, 150), (84, 144)],
                [
                    [(119, 82), (133, 81), (132, 102), (118, 101)],
                    [
                        (108, 118),
                        (121, 111),
                        (136, 112),
                        (145, 122),
                        (143, 146),
                        (105, 145),
                    ],
                ],
            ),
            1: (
                [(146, 97), (197, 80), (237, 98), (237, 153), (150, 148)],
                [
                    [(189, 88), (200, 89), (200, 109), (185, 106)],
                    [
                        (174, 124),
                        (191, 115),
                        (202, 119),
                        (217, 131),
                        (211, 152),
                        (168, 143),
                    ],
                ],
            ),
        },
    ),
    "east": (
        "front_return",
        {
            271: (
                [
                    (133, 20),
                    (228, 38),
                    (236, 46),
                    (237, 126),
                    (196, 159),
                    (139, 164),
                    (136, 83),
                ],
                [[(172, 46), (195, 41), (224, 49), (234, 68), (235, 100), (178, 102)]],
            ),
            273: (
                [(75, 9), (146, 31), (169, 50), (178, 120), (145, 151), (81, 164)],
                [[(98, 37), (114, 28), (141, 35), (149, 52), (147, 96), (100, 87)]],
            ),
        },
    ),
    "rear": (
        "rear_bay",
        {
            153: (
                [(59, 59), (157, 71), (173, 211), (141, 227), (84, 261), (51, 268)],
                [
                    [(71, 75), (104, 75), (107, 110), (70, 108)],
                    [(69, 136), (109, 137), (110, 184), (68, 183)],
                    [(69, 221), (109, 220), (109, 248), (68, 250)],
                ],
            ),
            154: (
                [(72, 64), (175, 74), (187, 208), (140, 234), (59, 260), (50, 255)],
                [
                    [(86, 77), (121, 77), (122, 110), (84, 110)],
                    [(81, 131), (122, 132), (122, 177), (81, 177)],
                    [(79, 211), (119, 210), (118, 239), (79, 240)],
                ],
            ),
        },
    ),
}


def build():
    measured = json.loads((CACHE / "measured/index.json").read_text())
    out = CACHE / "elevations"
    out.mkdir(exist_ok=True)
    stats = {}
    for key, (job, refs) in REFS.items():
        rows = cameras(job, 960)
        if key == "rear":
            d = measured["rear_wall"]
            normal = np.array(d["plane"])
            off = d["offset"]
        elif key == "gable":
            d = WALLS["upper_gable"]
            normal = np.r_[d["normal"], 0.0]
            off = normal @ d["right_junction"]
        else:
            d = WALLS["east_front"]
            normal = np.r_[d["normal"], 0.0]
            off = d["offset"]
        ns = (
            [0, 1, 3, 5, 6, 7, 8]
            if key == "gable"
            else [269, 270, 271, 273, 274, 275]
            if key == "east"
            else [149, 150, 151, 153, 154, 156, 157, 158, 159, 160]
        )
        vs = {n: view(n, rows[n], 960) for n in ns if n in rows and n not in HELD}
        masks = {n: raster(p, h, n, 960, 720) for n, (p, h) in refs.items()}
        for n in refs:
            anchor = vs[n]
            yy, xx = np.mgrid[1:719:2, 1:959:2]
            r = (
                np.stack([xx, yy, np.ones_like(xx)], axis=-1)
                @ np.linalg.inv(anchor.K).T
                @ anchor.R
            )
            div = r @ normal
            t = (off - anchor.center @ normal) / np.where(abs(div) > 0.05, div, np.inf)
            w = (anchor.center + r * t[..., None]).reshape(-1, 3)
            col = anchor.image[yy, xx]
            good = (masks[n][yy, xx] > 0) & (t > 0.3) & (t < 20) & (abs(div) > 0.18)
            b, g, red = col.astype("i2").transpose(2, 0, 1)
            good &= (red > b + 26) & (g > b + 15) & (abs(red - g) < 65) & (g > 75)
            ix = np.flatnonzero(good.ravel())
            pts = w[ix]
            src = col.reshape(-1, 3)[ix].astype("i2")
            votes = np.zeros(len(ix), "u1")
            wide = votes.copy()
            cross = votes.copy()
            for m, cam in vs.items():
                if m == n:
                    continue
                x, y, z, ok = visible(cam, pts)
                rgb = cam.image[y, x].astype("i2")
                bb, gg, rr = rgb.T
                ok &= (rr > bb + 22) & (gg > bb + 11) & (abs(rr - gg) < 69) & (gg > 69)
                if m in masks:
                    named = ok & (masks[m][y, x] > 0)
                    cross += named
                if ok.sum() > 20:
                    err = rgb - src
                    offset = np.clip(np.median(err[ok], axis=0), -21, 21)
                    ok &= abs(err - offset).mean(1) < 20
                votes += ok
                if np.linalg.norm(cam.center - anchor.center) > 0.22:
                    wide += ok
            good[:] = False
            good.ravel()[
                ix[(votes >= 2) & (wide >= 1) & ((cross >= 1) | (votes >= 3))]
            ] = True
            _, lab, st, _ = cv.connectedComponentsWithStats(good.astype("u1"))
            a = st[:, cv.CC_STAT_AREA]
            a[0] = 0
            good = a[lab] >= 16
            if good.sum() < 30:
                continue
            k = key + "_" + str(n)
            stats[k] = int(good.sum())
            np.savez_compressed(
                out / (k + ".npz"),
                w=w.reshape(*xx.shape, 3).astype("f4"),
                ok=good,
                tex=col,
                eye=anchor.center,
            )
    (OUTDIR / "elevation_cells.json").write_text(json.dumps(stats))
    doc, blob = read(outfile("room_walls"))
    s = Scene("Elevations")
    s.doc = doc
    s.payload = bytearray(blob)
    del blob
    count = 0
    for name in stats:
        with np.load(out / (name + ".npz")) as d:
            count += grid_mesh(
                s, "Elevation / " + name, d["w"], d["ok"], d["tex"], d["eye"]
            )
    doc["extras"]["elevation_faces"] = count
    s.write(outfile("elevations"))
    print(stats, "faces", count, flush=True)


if __name__ == "__main__":
    build()

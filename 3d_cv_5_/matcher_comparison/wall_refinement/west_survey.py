"""Use continuous COLMAP tracks along the walkway and re-localize its broken photo transition."""

from functools import lru_cache
import json
import cv2 as cv
import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from common import CACHE_ROOT, DEST, ROOMS, WALLS, calibration, image, project
from door_registration import WORK, coordinates
from stereo_house import estimate_depth
from stereo import View

AREA = CACHE_ROOT / "walkway"
AREA.mkdir(exist_ok=True)
TEST = {72, 75, 91, 97, 102}


class Survey:
    def __init__(self):
        self.model = pycolmap.Reconstruction(WORK / "global/0")
        self.scale, self.rot, self.shift = coordinates(self.model, "Entrance")
        self.ims = {int(im.name[6:11]): im for im in self.model.images.values()}

    def camera(self, n):
        im = self.ims[n]
        k = self.model.camera(im.camera_id)
        f, cx, cy, rad = k.params
        c = self.scale * self.rot @ im.projection_center() + self.shift
        b = self.rot @ im.cam_from_world().rotation.matrix().T
        return calibration(
            dict(
                n=n,
                basis=b,
                center=c,
                mirror=[],
                params=[f * 960 / k.width, cx * 960 / k.width, cy * 960 / k.width, rad],
            )
        )

    def tracks(self, n):
        im = self.ims[n]
        cam = self.model.camera(im.camera_id)
        pts = [p for p in im.points2D if p.has_point3D()]
        ids = np.array([p.point3D_id for p in pts])
        w = (
            np.array([self.model.point3D(i).xyz for i in ids]) @ self.rot.T * self.scale
            + self.shift
        )
        uv = np.array([p.xy for p in pts]) * 960 / cam.width
        return ids, w, uv


def photo_views(survey):
    views = []
    for n in range(69, 104):
        if n in TEST:
            continue
        c = survey.camera(n)
        k = c["K"].copy()
        k[:2, 2] -= 0.5
        maps = cv.initUndistortRectifyMap(k, c["D"], None, k, (960, 720), cv.CV_32FC1)
        rgb = cv.remap(image(n), *maps, cv.INTER_LINEAR)
        ids, w, _ = survey.tracks(n)
        ids, unique = np.unique(ids, return_index=True)
        w = w[unique]
        views.append(
            View(
                f"frame_{n:05d}.jpg",
                c["B"].T,
                c["C"],
                k,
                rgb,
                np.ones(rgb.shape[:2], bool),
                ids,
                w,
            )
        )
    return views


def stereo(survey):
    target = AREA / "native.json"
    if target.exists():
        return
    views = photo_views(survey)
    _, meta = estimate_depth(
        views, AREA, neighbors=6, threads=5, min_sources=1, tolerance=0.012, cycle=1.0
    )
    target.write_text(json.dumps(meta))
    print("Walkway stereo:", len(views), meta["pairs"], flush=True)


@lru_cache(40)
def features(n):
    k, d = cv.SIFT_create(nfeatures=4096, contrastThreshold=0.01).detectAndCompute(
        cv.cvtColor(image(n), cv.COLOR_BGR2GRAY), None
    )
    return np.float32([p.pt for p in k]) + 0.5, d


def bridge(survey):
    cam = survey.camera(103)
    normal = np.r_[WALLS["west_side"]["normal"], 0.0]
    off = WALLS["west_side"]["offset"]
    anchors = {}
    report = {}
    for n in range(92, 104):
        if n in TEST:
            continue
        ids, w, uv = survey.tracks(n)
        xy, d = features(n)
        dist, idx = cKDTree(uv).query(xy, k=1)
        good = (dist < 2.8) & (abs(w[idx] @ normal - off) < 0.095)
        anchors[n] = (xy, d, w[idx], good)
    # PnP bootstraps across the COLMAP component break. A planar lift can only
    # extend into pixels that are seen on that same surface in a registered source.
    from optics import intersect

    solved = {}
    for n in range(104, 111):
        xy, d = features(n)
        tags = []
        xyz = []
        for a, (src, desc, w, valid) in anchors.items():
            if abs(a - n) > 8:
                continue
            pairs = cv.BFMatcher().knnMatch(desc, d, k=2)
            ms = [
                (p.queryIdx, p.trainIdx)
                for p, q in pairs
                if p.distance < 0.79 * q.distance and valid[p.queryIdx]
            ]
            if len(ms) < 5:
                continue
            i, j = np.array(ms).T
            tags.extend(j.tolist())
            xyz.extend(w[i])
        if len(tags) < 10:
            break
        uni, ind = np.unique(tags, return_index=True)
        w = np.asarray(xyz)[ind]
        uv = xy[uni]
        held = np.arange(len(w)) % 5 == 2
        ok, rvec, t, inl = cv.solvePnPRansac(
            w[~held],
            uv[~held],
            cam["K"],
            cam["D"],
            iterationsCount=2000,
            reprojectionError=2.7,
            confidence=0.999,
            flags=cv.SOLVEPNP_EPNP,
        )
        if not ok or len(inl) < 12:
            break
        ii = np.flatnonzero(~held)[inl.ravel()]
        rvec, t = cv.solvePnPRefineLM(w[ii], uv[ii], cam["K"], cam["D"], rvec, t)
        b = cv.Rodrigues(rvec)[0].T
        c = -b @ t.ravel()
        dest = dict(cam, n=n, B=b, C=c)
        px, z = project(dest, w)
        errors = np.linalg.norm(px - uv, axis=1)
        delta = np.linalg.norm(
            c - (solved[n - 1]["C"] if n - 1 in solved else cam["C"])
        )
        if np.median(errors[held]) > 4.5 or delta > 1.8 or (z > 0).mean() < 0.95:
            break
        good = np.zeros(len(d), bool)
        good[uni[errors < 2.7]] = True
        lifted = intersect(dest, xy, normal, off)
        # In a weakly textured wall, track the shared crack/window neighbourhood
        # through successive photos instead of assigning the whole image a depth.
        support = cv.convexHull(xy[good].astype("f4"))
        mask = np.zeros((720, 960), "u1")
        cv.fillConvexPoly(mask, support.astype("i4"), 1)
        pix = xy.astype(int)
        b0, g, r = (
            image(n)[pix[:, 1].clip(0, 719), pix[:, 0].clip(0, 959)].astype("i2").T
        )
        good |= (
            (mask[pix[:, 1].clip(0, 719), pix[:, 0].clip(0, 959)] > 0)
            & (r > b0 + 25)
            & (g > b0 + 12)
            & (r > g - 7)
        )
        anchors[n] = (xy, d, lifted, good)
        solved[n] = dest
        report[n] = dict(
            n=n,
            inliers=len(ii),
            held_median_px=float(np.median(errors[held])),
            held_points=int(held.sum()),
            center=c.tolist(),
            basis=b.tolist(),
            original_center=survey.camera(n)["C"].tolist(),
            params=[cam["K"][0, 0], cam["K"][0, 2], cam["K"][1, 2], cam["D"][0]],
        )
    (AREA / "bridge.json").write_text(json.dumps(report, indent=2))
    print(
        "Bridge",
        [(n, r["inliers"], round(r["held_median_px"], 2)) for n, r in report.items()],
        flush=True,
    )


if __name__ == "__main__":
    cv.setNumThreads(2)
    s = Survey()
    bridge(s)
    stereo(s)

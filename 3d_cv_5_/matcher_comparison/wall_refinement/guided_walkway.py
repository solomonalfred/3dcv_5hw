"""Augment the local observation graph with pose-selected LoFTR matches before stereo fusion."""

import json
from itertools import combinations
from functools import lru_cache
import cv2 as cv
import numpy as np
from common import DEST, calibration, image, project
from west_survey import Survey, AREA, TEST, photo_views
from track_refine import NEW
from optics import rays, intersect
from stereo import estimate_depth
from walkway import build as wall, mask as photo_mask, POLYS, plaster
from walkway_detail import build as details
from pack_walkway import pack
from match import WEIGHTS


class Refined(Survey):
    def __init__(self):
        super().__init__()
        self.refined = {
            int(n): calibration(row)
            for n, row in json.loads((NEW / "pose_rows.json").read_text()).items()
        }

    def camera(self, n):
        return self.refined[n] if n in self.refined else super().camera(n)


@lru_cache(1)
def network():
    import torch
    from kornia.feature import LoFTR

    torch.set_num_threads(3)
    model = LoFTR(pretrained=None)
    weights = WEIGHTS / "loftr_outdoor.ckpt"
    if not weights.is_file():
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            "https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt",
            str(weights),
            hash_prefix="21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec",
        )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"])
    return model.eval()


def matches(a, b):
    location = AREA / "loftr_pairs"
    location.mkdir(exist_ok=True)
    file = location / f"{a}_{b}.npz"
    if not file.exists():
        import torch

        def frame(n):
            g = cv.resize(
                cv.cvtColor(image(n), cv.COLOR_BGR2GRAY),
                (640, 480),
                interpolation=cv.INTER_AREA,
            )
            return torch.from_numpy(g)[None, None].float() / 255

        with torch.inference_mode():
            result = network()({"image0": frame(a), "image1": frame(b)})
        p = (result["keypoints0"].numpy() + 0.5) * 1.5
        q = (result["keypoints1"].numpy() + 0.5) * 1.5
        np.savez(file, xy=p, other=q, confidence=result["confidence"].numpy())
    with np.load(file) as s:
        return s["xy"], s["other"], s["confidence"]


def bridge(s, spec):
    dst = 104
    measurements = []
    n = np.r_[spec["normal"], 0.0]
    for src in (98, 99, 100, 101, 103):
        p, q, conf = matches(src, dst)
        x, y = p.astype("i4").T
        use = (photo_mask(src)[y, x] > 0) & plaster(image(src)[y, x]) & (conf > 0.3)
        w = intersect(s.camera(src), p[use], n, spec["offset"])
        valid = (abs(w[:, 1] - 5) < 4) & (w[:, 2] > 0) & (w[:, 2] < 5)
        measurements.append((w[valid], q[use][valid], np.full(valid.sum(), src)))
    w, q, ids = map(np.concatenate, zip(*measurements))
    cam = s.camera(103)
    t = np.r_[n[1], -n[0], 0.0]
    origin = w.mean(0)
    coords = np.stack([(w - origin) @ t, w[:, 2] - origin[2]], axis=1)
    train = (ids != 101) & (ids != 99)
    uv = cv.undistortPoints(q[:, None], cam["K"], cam["D"], P=cam["K"]).reshape(-1, 2)
    h, inl = cv.findHomography(
        coords[train], uv[train], cv.USAC_MAGSAC, 3.0, maxIters=20000, confidence=0.9999
    )
    ids_train = np.flatnonzero(train)[inl.ravel() > 0]
    test = ~train
    pred = cv.perspectiveTransform(coords[None], h)[0]
    e = np.linalg.norm(pred - uv, axis=1)
    good = test & (e < 3)
    count = int(good.sum())
    record = dict(
        frame=dst,
        train=len(ids_train),
        test_candidates=int(test.sum()),
        test_agreement=count,
        test_sources=int(np.unique(ids[good]).size),
        accepted=bool(
            count >= 15 and np.unique(ids[good]).size >= 2 and len(ids_train) >= 30
        ),
    )
    (DEST / "walkway_bridge_test.json").write_text(json.dumps(record, indent=2))
    print("Independent bridge test", record, flush=True)
    return record


def guided_depth(s):
    views = photo_views(s)
    cams = {v.name: s.camera(int(v.name[6:11])) for v in views}
    candidates = set()
    for i, v in enumerate(views):
        a = int(v.name[6:11])
        ranks = []
        for j, o in enumerate(views):
            b = int(o.name[6:11])
            if i >= j or b - a < 3 or b - a > 19:
                continue
            t = np.linalg.norm(v.center - o.center)
            dir = v.R[2] @ o.R[2]
            if 0.22 < t < 2.1 and dir > 0.48:
                overlap = np.intersect1d(v.ids, o.ids).size
                ranks.append((dir * np.sqrt(t) * (5 + min(overlap, 100)), j))
        for _, j in sorted(ranks, reverse=True)[:2]:
            candidates.add((i, j))
    start = max(int(v.ids.max()) for v in views) + 1
    details = []
    for i, j in sorted(candidates):
        a, b = views[i], views[j]
        ca, cb = cams[a.name], cams[b.name]
        p, q, prob = matches(ca["n"], cb["n"])
        pa = cv.undistortPoints(p[:, None], ca["K"], ca["D"]).reshape(-1, 2)
        pb = cv.undistortPoints(q[:, None], cb["K"], cb["D"]).reshape(-1, 2)
        h = cv.triangulatePoints(ca["P"], cb["P"], pa.T, pb.T).T
        finite = abs(h[:, 3]) > 1e-8
        w = h[finite, :3] / h[finite, 3, None]
        ra, za = project(ca, w)
        rb, zb = project(cb, w)
        va = w - ca["C"]
        vb = w - cb["C"]
        cos = np.einsum("ij,ij->i", va, vb) / np.maximum(
            1e-9, np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1)
        )
        ok = (
            (prob[finite] > 0.42)
            & (za > 0.25)
            & (zb > 0.25)
            & (za < 13)
            & (zb < 13)
            & (cos < np.cos(np.radians(1.6)))
        )
        ok &= (np.linalg.norm(ra - p[finite], axis=1) < 1.9) & (
            np.linalg.norm(rb - q[finite], axis=1) < 1.9
        )
        w = w[ok]
        if len(w) >= 18:
            # One track per small image bin prevents repetitive plaster from dominating pair selection.
            _, ix = np.unique(
                np.floor(ra[ok] / 10).astype("i4"), axis=0, return_index=True
            )
            w = w[ix]
            ident = np.arange(start, start + len(w))
            start += len(w)
            for view in (a, b):
                view.points = np.vstack((view.points, w))
                view.ids = np.r_[view.ids, ident]
        details.append(
            dict(a=ca["n"], b=cb["n"], learned_pairs=len(p), triangulated=len(w))
        )
    _, meta = estimate_depth(
        views, NEW, neighbors=6, threads=5, min_sources=1, tolerance=0.012, cycle=1.0
    )
    (NEW / "native.json").write_text(json.dumps(meta))
    (DEST / "walkway_retrieval.json").write_text(json.dumps(details, indent=2))
    print(
        "LoFTR spatial/temporal",
        len(details),
        "pairs",
        sum(d["triangulated"] for d in details),
        flush=True,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    s = Refined()
    bridge(s, json.loads((DEST / "walkway_survey.json").read_text()))
    if not (NEW / "native.json").exists():
        guided_depth(s)
    wall(s, NEW, "guided", True)
    details(s, NEW, "guided")
    (DEST / "guided_pack.json").write_text(
        json.dumps(pack("FlexGlue", "guided", NEW), indent=2)
    )

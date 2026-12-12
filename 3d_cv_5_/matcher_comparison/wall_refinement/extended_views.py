"""Re-register overlapping sparse components to measured site cameras before multi-view stereo."""

from pathlib import Path
import json
import sys
import cv2 as cv
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation
from common import DEST, CACHE_ROOT, ROOMS, BASE, corrected_row, image, EXCLUDED
from stereo_house import estimate_depth
from stereo import View, select_pairs
from check_runs import camera_sets

OUTDIR = DEST / "extended"
CACHE = CACHE_ROOT / "extended"
for directory in (OUTDIR, CACHE):
    directory.mkdir(exist_ok=True)
WORK = Path("/tmp/full_house_colmap")
JOBS = {
    "rear_bay": ("Bay windows", 135, 168),
    "rear_garden": ("Bay windows", 106, 185),
    "front_roof": ("Entrance", 0, 50),
    "front_return": ("Front return", 244, 279),
    "living": ("Living room", 345, 414),
    "hall": ("Hall", 278, 325),
    "peach": ("Peach bedroom", 847, 898),
    "green": ("Green bedroom", 817, 849),
    "study": ("Study", 703, 758),
    "kitchen": ("Kitchen", 467, 512),
}
HELD = (
    set(EXCLUDED)
    | {r["n"] for group in camera_sets().values() for r in group.values()}
    | {2, 33, 45, 115, 126, 137, 152, 162, 177, 359, 399, 814, 892, 878}
)


def fit(rec, rows):
    ims = {int(im.name[6:11]): im for im in rec.images.values()}
    common = [n for n in sorted(rows) if n in ims]
    if len(common) < 6:
        return
    src = np.array([ims[n].projection_center() for n in common])
    dst = np.array([rows[n]["center"] for n in common])
    rr = Rotation.from_matrix(
        [
            np.asarray(rows[n]["basis"]) @ ims[n].cam_from_world().rotation.matrix()
            for n in common
        ]
    )
    held = np.arange(len(common)) % 4 == 1
    mask = ~held
    if np.ptp(dst[mask], axis=0).max() < 0.22:
        return
    for _ in range(3):
        rot = rr[mask].mean()
        b = rot.apply(src)
        x = b[mask] - b[mask].mean(0)
        y = dst[mask] - dst[mask].mean(0)
        scale = float((x * y).sum() / max(1e-8, (x * x).sum()))
        shift = np.median(dst[mask] - scale * b[mask], axis=0)
        dist = np.linalg.norm(scale * b + shift - dst, axis=1)
        angles = (rr * rot.inv()).magnitude() * 180 / np.pi
        mask = (
            (~held)
            & (dist < max(0.04, np.median(dist[~held]) * 2.5))
            & (angles < max(1.0, np.median(angles[~held]) * 2.5))
        )
        if mask.sum() < 4 or scale <= 0:
            return
    return dict(
        rotation=rot.as_matrix().tolist(),
        scale=scale,
        shift=shift.tolist(),
        shared=len(common),
        held=len(dist[held]),
        p90_center_m=float(np.percentile(dist[held], 90)),
        p90_rotation_deg=float(np.percentile(angles[held], 90)),
        inliers=int(mask.sum()),
    )


def discover():
    report = {}
    for job, (label, lo, hi) in JOBS.items():
        rows = {r["n"]: corrected_row(label, r) for r in ROOMS[label]}
        candidates = []
        for path in (
            list((WORK / "sparse").glob("*/images.bin"))
            + list((WORK / "global").glob("*/images.bin"))
            + list(
                (BASE.parent / "colmap_components/exterior/sparse").glob("*/images.bin")
            )
        ):
            rec = pycolmap.Reconstruction(path.parent)
            reg = fit(rec, rows)
            if not reg:
                continue
            ims = {int(im.name[6:11]): im for im in rec.images.values()}
            ns = [n for n in sorted(ims) if lo <= n <= hi]
            features = sum(sum(p.has_point3D() for p in ims[n].points2D) for n in ns)
            reg.update(path=str(path.parent), frames=ns, features=int(features))
            if reg["p90_center_m"] > 0.35 or reg["p90_rotation_deg"] > 4 or len(ns) < 6:
                continue
            candidates.append(reg)
        if not candidates:
            continue
        # The yard pass needs a component with confirmed tracks continuing away from the bay.
        # Site-fit quality and track support decide between candidate components.
        best = max(
            candidates,
            key=lambda x: (
                np.log1p(x["features"])
                * np.sqrt(len(x["frames"]))
                / (1 + 8 * x["p90_center_m"] + x["p90_rotation_deg"] * 0.12)
            ),
        )
        if job == "rear_bay":
            close = [
                x
                for x in candidates
                if x["p90_center_m"] < 0.01 and x["p90_rotation_deg"] < 0.1
            ]
            if close:
                best = max(close, key=lambda x: x["features"])
        report[job] = best
        print(
            job,
            Path(best["path"]).parts[-2:],
            len(best["frames"]),
            best["p90_center_m"],
            best["p90_rotation_deg"],
            flush=True,
        )
    (OUTDIR / "registration.json").write_text(json.dumps(report, indent=2))


def cameras(job, width=768):
    # A portable export contains the camera and track data of the fitted COLMAP components.
    snapshot = OUTDIR / "calibrated" / (job + ".npz")
    if snapshot.is_file():
        with np.load(snapshot) as data:
            frame_ids = data["frames"]
            intr = data["K0"]
            radial = data["radial"]
            rotations = data["rotations"]
            centers = data["centers"]
            unique = data["ids"]
            xyz = data["xyz"]
            stops = data["offsets"]
            indices = data["indices"]
        rows = {}
        for i, n in enumerate(frame_ids):
            K0 = intr[i]
            K = K0.copy()
            K[:2] *= width / 960
            K[:2, 2] += (width / 960 - 1) * 0.5
            ids = indices[stops[i] : stops[i + 1]]
            rows[int(n)] = (
                K0,
                K,
                radial[i],
                rotations[i],
                centers[i],
                unique[ids],
                xyz[ids],
            )
        return rows
    reg = json.loads((OUTDIR / "registration.json").read_text())[job]
    rec = pycolmap.Reconstruction(reg["path"])
    ims = {int(im.name[6:11]): im for im in rec.images.values()}
    rot = np.asarray(reg["rotation"])
    scale = reg["scale"]
    shift = np.array(reg["shift"])
    out = {}
    for n in reg["frames"]:
        im = ims[n]
        m = rec.camera(im.camera_id)
        f, cx, cy, rad = m.params
        intr = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        K = intr.copy()
        K[:2] *= width / m.width
        K[:2, 2] -= 0.5
        K0 = intr.copy()
        K0[:2] *= 960 / m.width
        K0[:2, 2] -= 0.5
        cs = scale * rot @ im.projection_center() + shift
        ids = np.unique([p.point3D_id for p in im.points2D if p.has_point3D()]).astype(
            np.int64
        )
        w = (
            np.array([rec.point3D(int(i)).xyz for i in ids]).reshape(-1, 3)
            @ rot.T
            * scale
            + shift
        )
        out[n] = (K0, K, rad, im.cam_from_world().rotation.matrix() @ rot.T, cs, ids, w)
    return out


def view(n, row, width):
    K0, K, rad, R, c, ids, w = row
    maps = cv.initUndistortRectifyMap(
        K0, np.array([rad, 0, 0, 0.0]), None, K, (width, width * 3 // 4), cv.CV_32FC1
    )
    valid = (maps[0] >= 0) & (maps[0] < 959) & (maps[1] >= 0) & (maps[1] < 719)
    rgb = cv.remap(image(n), *maps, cv.INTER_LINEAR)
    return View(f"frame_{n:05d}.jpg", R, c, K, rgb, valid, ids, w)


def selected(job, info):
    ns = [n for n in sorted(info) if n not in HELD]
    spacing = 1 if job in ("rear_bay", "front_roof", "front_return") else 2
    keep = [ns[0]]
    for n in ns[1:]:
        if n - keep[-1] >= spacing:
            keep.append(n)
    return keep


def stereo_job(job):
    cv.setNumThreads(1)
    root = CACHE / job
    root.mkdir(exist_ok=True)
    if (root / "stereo.json").is_file():
        return
    width = 768
    data = cameras(job, width)
    nums = selected(job, data)
    vs = [view(n, data[n], width) for n in nums]
    _, report = estimate_depth(
        vs, root, neighbors=5, threads=3, min_sources=1, tolerance=0.014, cycle=1.2
    )
    report.update(frames=nums, width=width)
    (root / "stereo.json").write_text(json.dumps(report))
    print("DONE", job, report["successful_pairs"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        discover()
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(stereo_job, sys.argv[1:]))

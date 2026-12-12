"""XFeat detector and mutual descriptor matching as used in the course project."""

import sys
import cv2 as cv
import torch
import numpy as np
from match import (
    CACHE,
    WEIGHTS,
    DEVICE,
    NPOINTS,
    DETECTOR_SIZE,
    photo,
    native_gray,
    plan,
    triples,
    save,
)

sys.path.insert(0, str(WEIGHTS / "xfeat_repo"))
from modules.xfeat import XFeat


def run():
    torch.set_num_threads(2)
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for XFeat")
    model = XFeat(top_k=NPOINTS, detection_threshold=0.008)
    rooms = plan()
    directory = CACHE / "XFeat"
    output = CACHE / "match_XFeat"
    directory.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    descriptors = {}
    for n in sorted({c["n"] for seq in rooms.values() for c in seq}):
        f = directory / f"{n}.npz"
        if not f.exists():
            gray = cv.cvtColor(
                cv.resize(photo(n), DETECTOR_SIZE, interpolation=cv.INTER_AREA),
                cv.COLOR_BGR2GRAY,
            )
            result = model.detectAndCompute(
                torch.from_numpy(gray)[None, None].to(model.dev).float() / 255
            )[0]
            size = DETECTOR_SIZE
            if NPOINTS >= 4096 and len(result["keypoints"]) < NPOINTS:
                hi = cv.resize(
                    native_gray(n), (1536, 1152), interpolation=cv.INTER_AREA
                )
                full = model.detectAndCompute(
                    torch.from_numpy(hi)[None, None].to(model.dev).float() / 255,
                    detection_threshold=0.004,
                )[0]
                if len(full["keypoints"]) > len(result["keypoints"]):
                    result, size = full, hi.shape[::-1]
            xy = result["keypoints"].cpu().numpy()
            k = ((xy + 0.5) / np.float32(size) * 2 - 1)[None]
            save(f, k=k, d=result["descriptors"].cpu().numpy())
        with np.load(f) as data:
            descriptors[n] = (
                torch.as_tensor(data["d"], device=model.dev)
                if DEVICE == "cuda"
                else data["d"]
            )
    pairs = sorted(
        {
            p
            for seq in rooms.values()
            for a, b, c in triples(seq)
            for p in ((a, b), (a, c), (b, c))
        }
    )
    for a, b in pairs:
        f = output / f"{a}_{b}.npz"
        if f.exists():
            continue
        d, e = descriptors[a], descriptors[b]
        corr = np.empty((0, 2), "i4")
        if min(len(d), len(e)):
            sim = d @ e.T
            j = sim.argmax(1)
            i = (
                torch.arange(len(j), device=model.dev)
                if DEVICE == "cuda"
                else np.arange(len(j))
            )
            good = (sim.T.argmax(1)[j] == i) & (sim[i, j] > 0.72)
            if DEVICE == "cuda":
                corr = torch.stack([i[good], j[good]], 1).cpu().numpy().astype("i4")
            else:
                corr = np.column_stack([i[good], j[good]]).astype("i4")
        save(f, m=corr, device=DEVICE)
    print("XFeat", len(descriptors), "photos,", len(pairs), "pairs")


if __name__ == "__main__":
    run()

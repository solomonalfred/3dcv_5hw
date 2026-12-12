"""Extract and match three methods on the same calibrated photo sequences."""

import argparse
import json
import os
import time
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
PHOTOS = Path(os.environ.get("HOUSE_PHOTOS", HERE.parents[1] / "3d_cv_5/photos"))
WEIGHTS = Path(os.getenv("HOUSE_WEIGHTS", "/tmp/house_matchers"))
DEVICE = os.getenv("HOUSE_DEVICE", "cpu")
CACHE = Path(os.getenv("HOUSE_CACHE", f"/tmp/house_matchers/run_{DEVICE}"))
NPOINTS = int(os.getenv("HOUSE_POINTS", "768"))
DETECTOR_SIZE = (896, 672) if NPOINTS >= 4096 else (512, 384)
cv.setNumThreads(1)


def photo(n):
    flags = cv.IMREAD_REDUCED_COLOR_2 | cv.IMREAD_IGNORE_ORIENTATION
    img = cv.imread(str(PHOTOS / f"frame_{n:05d}.jpg"), flags)
    if img is None:
        raise FileNotFoundError(n)
    return cv.resize(img, (960, 720), interpolation=cv.INTER_AREA)


def native_gray(n):
    path = PHOTOS / f"frame_{n:05d}.jpg"
    gray = cv.imread(str(path), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
    if gray is None:
        raise FileNotFoundError(path)
    return gray


def tensor(img, w, h):
    rgb = cv.cvtColor(
        cv.resize(img, (w, h), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB
    )
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype="f4") / 255


def session(name):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = int(os.getenv("HOUSE_THREADS", "4"))
    opt.inter_op_num_threads = 1
    opt.log_severity_level = 3
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opt.enable_cpu_mem_arena = False
    provider = "CUDAExecutionProvider" if DEVICE == "cuda" else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} missing from ONNX Runtime")
    if DEVICE == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    sess = ort.InferenceSession(
        str(WEIGHTS / (name + ".onnx")),
        opt,
        providers=[
            (
                provider,
                {
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            )
        ]
        if DEVICE == "cuda"
        else [provider],
    )
    if sess.get_providers()[0] != provider:
        raise RuntimeError(f"Unable to use {provider} for {name}")
    if DEVICE == "cuda":
        sess.disable_fallback()
    print(name, provider, flush=True)
    return sess


def plan():
    return json.loads((HERE / "cameras.json").read_text())


def triples(seq):
    return [tuple(c["n"] for c in seq[i : i + 3]) for i in range(len(seq) - 2)]


def save(path, **arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            np.savez(file, **arrays)
            file.flush()
            try:
                os.link(temp, path)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)


def run(stage):
    if NPOINTS >= 4096 and stage in ("SIFT", "match_SIFT"):
        cv.setNumThreads(int(os.getenv("HOUSE_SIFT_THREADS", "3")))
    directory = CACHE / stage
    directory.mkdir(exist_ok=True, parents=True)
    rooms = plan()
    fr = sorted({c["n"] for seq in rooms.values() for c in seq})
    pairs = sorted(
        {
            (x, y)
            for seq in rooms.values()
            for a, b, c in triples(seq)
            for x, y in [(a, b), (a, c), (b, c)]
        }
    )
    if stage.startswith("match_"):
        method = stage[6:]
        items = pairs
        model = (
            None
            if method == "SIFT"
            else session(
                os.getenv("HOUSE_LOMA_MATCHER", "loma_matcher_B128")
                if method == "LoMa"
                else os.getenv("HOUSE_FLEX_MATCHER", "flexglue_matcher_early_stop")
            )
        )
    else:
        items = fr
        names = {
            "DaD": "loma_detector",
            "LoMa": "loma_descriptor_dedode_b",
            "FlexGlue": "flexglue_descriptor",
        }
        model = session(names[stage]) if stage in names else None

    @lru_cache(8)
    def feature(stage, n):
        with np.load(CACHE / stage / f"{n}.npz") as f:
            return dict(f)

    sift = cv.SIFT_create(
        nfeatures=NPOINTS, contrastThreshold=0.008 if NPOINTS >= 4096 else 0.04
    )
    bf = cv.BFMatcher(cv.NORM_L2)
    start = time.monotonic()
    if os.getenv("HOUSE_ORDER") == "reverse":
        items = list(reversed(items))
    elif os.getenv("HOUSE_ORDER") == "middle":
        cut = len(items) // 2
        items = items[cut:] + items[:cut]
    for i, item in enumerate(items):
        key = str(item) if isinstance(item, int) else "_".join(map(str, item))
        path = directory / (key + ".npz")
        if path.exists():
            continue
        if stage == "DaD":
            k, score = model.run(
                None,
                {
                    "image": tensor(photo(item), *DETECTOR_SIZE),
                    "num_keypoints": np.array([NPOINTS], "i8"),
                },
            )
            ok = np.isfinite(k[0]).all(1) & (score[0] > 0) & (np.abs(k[0]) <= 1).all(1)
            save(path, k=k[:, ok])
        elif stage == "SIFT":
            gray = cv.cvtColor(
                cv.resize(photo(item), DETECTOR_SIZE, interpolation=cv.INTER_AREA),
                cv.COLOR_BGR2GRAY,
            )
            k, d = sift.detectAndCompute(gray, None)
            size = DETECTOR_SIZE
            if NPOINTS >= 4096 and len(k) < NPOINTS:
                full = native_gray(item)
                wide, desc = sift.detectAndCompute(full, None)
                if len(wide) > len(k):
                    k, d, size = wide, desc, full.shape[::-1]
            if len(k) > NPOINTS and NPOINTS >= 4096:
                keep = np.argsort([-p.response for p in k], kind="stable")[:NPOINTS]
                k = [k[i] for i in keep]
                d = d[keep]
            pts = np.float32([p.pt for p in k]).reshape(-1, 2)
            norm = (pts + 0.5) / np.float32(size) * 2 - 1
            save(path, k=norm[None], d=d if d is not None else np.empty((0, 128), "f4"))
        elif stage == "LoMa":
            d = model.run(
                None,
                {
                    "image": tensor(photo(item), 784, 784),
                    "keypoints": feature("DaD", item)["k"],
                },
            )[0]
            save(path, d=d)
        elif stage == "FlexGlue":
            d = model.run(None, {"image": tensor(photo(item), 512, 512)})[0]
            save(path, d=d)
        else:
            a, b = item
            d, e = (feature(method, n)["d"] for n in item)
            if method == "SIFT":

                def ratio(q, t):
                    if min(len(q), len(t)) < 2:
                        return set()
                    return {
                        (m.queryIdx, m.trainIdx)
                        for m, s in bf.knnMatch(q, t, k=2)
                        if m.distance < 0.8 * s.distance
                    }

                if DEVICE == "cuda" and NPOINTS >= 4096 and min(len(d), len(e)) >= 2:
                    import torch

                    td, te = (torch.as_tensor(x, device="cuda") for x in (d, e))
                    dist = torch.cdist(td, te)
                    fwd, j = dist.topk(2, dim=1, largest=False)
                    back, i = dist.T.topk(2, dim=1, largest=False)
                    rows = torch.arange(len(d), device="cuda")
                    dst = j[:, 0]
                    good = (
                        (i[dst, 0] == rows)
                        & (fwd[:, 0] < 0.8 * fwd[:, 1])
                        & (back[dst, 0] < 0.8 * back[dst, 1])
                    )
                    out = torch.stack([rows[good], dst[good]], 1).cpu().numpy()
                else:
                    out = sorted(ratio(d, e) & {(b, a) for a, b in ratio(e, d)})
            else:
                k, l = (feature("DaD", n)["k"] for n in item)
                if method == "LoMa":
                    idx, scores = model.run(
                        ["m0", "mscores0"], dict(kpts0=k, kpts1=l, desc0=d, desc1=e)
                    )
                    ok = (idx[0] >= 0) & (scores[0] >= 0.1)
                else:
                    size = np.full((1, 2), 512, "f4")
                    settings = {
                        p: np.asarray(v, dtype="f4")
                        for p, v in dict(
                            filter_threshold=0.1,
                            max_distance_px=3.0,
                            min_covisibility=0.5,
                            early_stop_decay=0.5,
                        ).items()
                    }
                    idx = model.run(
                        ["matches0"],
                        dict(
                            features0=d,
                            features1=e,
                            kpts0=(k + 1) * 256,
                            kpts1=(l + 1) * 256,
                            image_size0=size,
                            image_size1=size,
                            **settings,
                        ),
                    )[0]
                    ok = idx[0] >= 0
                out = np.column_stack([np.flatnonzero(ok), idx[0, ok]])
            save(path, m=np.asarray(out, "i4").reshape(-1, 2), device=DEVICE)
        if i % 20 == 0 or i + 1 == len(items):
            print(
                stage,
                i + 1,
                "/",
                len(items),
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stages",
        nargs="+",
        choices=[
            "DaD",
            "LoMa",
            "FlexGlue",
            "SIFT",
            "match_LoMa",
            "match_FlexGlue",
            "match_SIFT",
        ],
    )
    for stage in parser.parse_args().stages:
        run(stage)

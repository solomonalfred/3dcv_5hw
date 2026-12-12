"""Input preparation, intrinsic priors, sparse reconstruction and diagnostics."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def natural_key(name):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name)]


def prepare(source, target, max_side, *, rotation=0, step=1, recursive=False):
    """Stage normalized photos with safe unique names. Preserve original names separately."""
    source = Path(source).resolve()
    target.mkdir(parents=True, exist_ok=True)
    found = source.rglob("*") if recursive else source.glob("*")
    files = sorted(
        (p for p in found if p.is_file() and p.suffix.lower() in FORMATS),
        key=lambda p: natural_key(p.relative_to(source).as_posix()),
    )
    if len(files) < 2:
        raise ValueError(f"Found only {len(files)} supported photos in {source}.")
    selected = files[::step]
    saved, skipped, seen = [], [], set()
    for path in selected:
        name = path.relative_to(source).as_posix()
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                skipped.append({"name": name, "reason": "exact duplicate"})
                continue
            with Image.open(path) as raw:
                exif = raw.getexif()
                try:
                    details = exif.get_ifd(34665)
                except (ValueError, KeyError, TypeError, OSError):
                    details = {}
                focal35 = float(details.get(41989, exif.get(41989, 0)) or 0)
                focal35 = focal35 if 3 < focal35 < 2000 else 0
                focal_mm = float(details.get(37386, 0) or 0)
                camera = [
                    str(exif.get(271, "")),
                    str(exif.get(272, "")),
                    str(details.get(42036, "")),
                    round(focal_mm, 2),
                    round(focal35, 2),
                ]
                oriented = ImageOps.exif_transpose(raw)
                if rotation:
                    oriented = oriented.rotate(-rotation, expand=True)
                w0, h0 = oriented.size
                if min(w0, h0) < 80:
                    raise ValueError("short side under 80 pixels")
                dest = f"{len(saved):06d}.jpg"
                if (
                    max(w0, h0) <= max_side
                    and raw.format == "JPEG"
                    and not rotation
                    and (exif.get(274, 1) == 1)
                    and raw.mode == "RGB"
                ):
                    shutil.copyfile(path, target / dest)
                    w, h = w0, h0
                else:
                    oriented.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                    oriented.convert("RGB").save(target / dest, quality=97, subsampling=0)
                    w, h = oriented.size
                focal = focal35 * math.hypot(w, h) / math.hypot(36, 24) if focal35 else None
                group = json.dumps([*camera, w, h], ensure_ascii=False)
                saved.append(
                    dict(
                        file=dest,
                        name=name,
                        width=w,
                        height=h,
                        sha256=digest,
                        group=group,
                        prior=focal,
                    )
                )
                seen.add(digest)
        except (
            ValueError,
            OSError,
            UnidentifiedImageError,
            SyntaxError,
            TypeError,
            ZeroDivisionError,
            Image.DecompressionBombError,
        ) as error:
            skipped.append(dict(name=name, reason=str(error)))
    if len(saved) < 2:
        raise ValueError(f"Only {len(saved)} usable, unique photos. Skips: {skipped[:3]}")
    if skipped:
        warnings.warn(f"Skipped {len(skipped)} unreadable or duplicate photos.")
    return dict(found=len(files), sampled=len(selected), photos=saved, skipped=skipped)


def reconstruct_sparse(source, work, options):
    import pycolmap as pc
    from sfm import estimate

    pc.logging.minloglevel = pc.logging.WARNING
    inputs = prepare(
        source,
        work / "images",
        options.side,
        rotation=options.rotate,
        step=options.step,
        recursive=options.recursive,
    )
    save_json(work / "inputs.json", inputs)
    photos = inputs["photos"]
    groups = {r["file"]: r["group"] for r in photos}
    priors = {r["group"]: r["prior"] for r in photos if r["prior"]}
    retrieval_file = None
    if getattr(options, "dino", False) and len(photos) > 20:
        retrieval_file = work / "retrieval.npz"
        script = Path(__file__).with_name("learned_retrieval.py")
        command = [
            options.dino_python or sys.executable,
            str(script),
            "--images",
            str(work / "images"),
            "--output",
            str(retrieval_file),
        ]
        if options.weights:
            command.extend(["--weights", str(options.weights)])
        subprocess.run(command, check=True)
    result = estimate(
        work / "images",
        work,
        list(groups),
        groups,
        mode=options.pairing,
        threads=options.threads,
        max_features=options.features,
        focal_px=options.focal_px,
        focal_priors=priors,
        retrieval_file=retrieval_file,
        matcher=getattr(options, "matcher", "flann"),
    )
    for i, model in enumerate(result):
        folder = work / "sparse" / str(i)
        folder.mkdir(parents=True, exist_ok=True)
        model.write(folder)
        print(
            f"Component {i}: {model.num_reg_images()} cameras, {model.num_points3D()} landmarks, "
            f"mean track reprojection error {model.compute_mean_reprojection_error():.3f} px",
            flush=True,
        )
    return inputs, result

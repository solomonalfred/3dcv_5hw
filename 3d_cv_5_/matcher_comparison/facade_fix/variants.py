"""Export each earlier matcher/filter combination in the corrected site coordinates."""

import json
import multiprocessing as mp
import os
from pathlib import Path
import cv2 as cv
import numpy as np
from rebuild import OUT, BASE, EXTERIOR, assemble, outside, transform
from build import CONTROLS, calibration, holdouts, plan, rgb_cloud, triangulate, triples
from front_texture import add_patches
from package import unpack, render
from room_bounds import clip
from compare import score_image, view
from reconstruct import save

DEST = OUT / "registered_variants"


class FacadeParts:
    def __init__(self):
        self.meshes = []

    def add(self, *args, **kwargs):
        self.meshes.append((args, kwargs))


def corrected(row, label):
    if label not in CORRECTIONS:
        return row
    reg = CORRECTIONS[label]
    return dict(
        row,
        center=transform(np.array(row["center"]), reg),
        basis=np.array(reg["rotation"]) @ row["basis"],
    )


def export(row):
    recipe = dict.fromkeys(ROOMS, row)
    scene, stats = assemble(
        recipe, CORRECTIONS, WALLS, row["method"] + " · " + row["title"]
    )
    for args, kwargs in PANELS.meshes:
        scene.add(*args, **kwargs)
    file = DEST / (Path(row["glb"]).stem + "_registered.glb")
    scene.write(file)
    del scene
    geometry = unpack(file)
    metrics = {}
    for group, views in VIEWS.items():
        scores = []
        for pose, ref, valid in views:
            im, _ = render(geometry, *pose)
            scores.append(score_image(np.asarray(im), ref, valid)[0]["photo_agreement"])
        metrics[group] = float(np.median(scores))
    print(row["method"], row["variant"], file.name, metrics, flush=True)
    return dict(
        method=row["method"],
        variant=row["variant"],
        title=row["title"],
        glb=file.name,
        ply="points_" + row["method"] + "_registered.ply",
        **metrics,
        triangles=sum(v["exported"] for v in stats.values())
        + sum(len(args[2]) for args, _ in PANELS.meshes)
        + 6,
        rooms=len(stats),
        crossing_front=sum(v.get("front_exported", 0) for v in stats.values()),
    )


def export_points(method):
    held = set(holdouts(ROOMS).values())
    chunks = []
    for label, seq in ROOMS.items():
        cams = {r["n"]: calibration(r) for r in seq}
        shapes = {
            int(n): np.asarray(s, "f4")
            for n, s in CONTROLS["silhouettes"].get(label, {}).items()
            if int(n) in cams
        }
        for ns in triples(seq):
            if held.intersection(ns):
                continue
            data = triangulate(method, label, cams, ns, shapes)
            if data is None:
                continue
            w, pixels, _ = data
            if label in CORRECTIONS:
                w = transform(w, CORRECTIONS[label])
            if not len(w):
                continue
            ix = np.arange(len(w))
            if label not in EXTERIOR:
                ix = clip(label, w, ix[:, None]).ravel()
                offending = outside(w, ix[:, None].repeat(3, axis=1), WALLS)
                ix = ix[~(offending[0] | offending[1])]
            if len(ix):
                chunks.append((w[ix], rgb_cloud(ns[1], pixels[ix])))
    path = DEST / ("points_" + method + "_registered.ply")
    save(path.with_suffix(".partial"), chunks, 0.015)
    path.with_suffix(".partial").replace(path)


if __name__ == "__main__":
    cv.setNumThreads(1)
    report = json.loads((OUT / "yellow_facade_alignment.json").read_text())
    CORRECTIONS = report["registration"]
    WALLS = report["walls"]
    ROOMS = plan()
    held = holdouts(ROOMS)
    VIEWS = {
        "control": [
            view(corrected(next(r for r in seq if r["n"] == held[label]), label))
            for label, seq in ROOMS.items()
        ],
        "extra": [
            view(corrected(row, label))
            for label, row in json.loads(
                (BASE / "extra_views.json").read_text()
            ).items()
        ],
    }
    PANELS = FacadeParts()
    add_patches(PANELS, WALLS)
    rows = json.loads((OUT / "all_results.json").read_text())
    DEST.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(
        int(os.getenv("HOUSE_PACK_WORKERS", "3")), maxtasksperchild=4
    ) as pool:
        results = pool.map(export, rows, chunksize=1)
        pool.map(export_points, sorted({r["method"] for r in rows}))
        pool.close()
        pool.join()
    results.sort(key=lambda r: r["control"], reverse=True)
    (DEST / "comparison.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False)
    )
    text = [
        "# Сравнение после привязки комнат к уличному фасаду",
        "",
        "Все модели используют одну привязку камер, одинаковые измеренные фрагменты фасада и 4096 ключевых точек на кадр. Проценты показывают медианную долю пикселей с совпавшим цветом на фотографиях. Поверхности комнат проверены по ступенчатой границе уличного фасада.",
        "",
        "| Метод | Режим | 17 контрольных фото | 12 дополнительных фото | Единая модель | Разреженные точки |",
        "|---|---|---:|---:|---|---|",
    ]
    for r in results:
        text.append(
            f"| {r['method']} | {r['title']} | {r['control']:.1%} | {r['extra']:.1%} | [GLB]({r['glb']}) | [PLY]({r['ply']}) |"
        )
    (DEST / "results.md").write_text("\n".join(text) + "\n")

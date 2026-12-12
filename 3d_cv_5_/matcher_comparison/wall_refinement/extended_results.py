"""Reopen the final file and compare every exported variant on the same photographed regions."""

from pathlib import Path
import json
import numpy as np
from common import (
    DEST,
    ZUP,
    ROOMS,
    EXTERIOR,
    WALLS,
    read,
    unpack,
    render,
    corrected_row,
    outside,
)
from check_runs import camera_sets, true_side_row
from compare import score_image, view
from extended_export import outfile, NAMES, OUTDIR
from extended_views import JOBS, CACHE


def qualities():
    entries = {}
    for f in OUTDIR.glob("*_audit.json"):
        mode = f.name.removesuffix("_audit.json")
        row = json.loads(f.read_text())

        def avg(key, metric):
            return float(np.mean([v[metric] for v in row[key].values()]))

        entries[mode] = dict(
            points=row["points"],
            triangles=row["faces"],
            photos=len(row["whole"]),
            mean_photo_agreement=avg("whole", "agreement"),
            mean_region_agreement=avg("regions", "agreement"),
            mean_region_coverage=avg("regions", "coverage"),
        )
    return entries


def export():
    variants = qualities()
    mode = max(
        variants,
        key=lambda m: (
            (variants[m]["mean_photo_agreement"] + variants[m]["mean_region_agreement"])
            / 2
        ),
    )
    assert mode != "previous"
    file = outfile(mode)
    d, buf = read(file)
    del buf
    geom = unpack(file)
    count = bad = 0
    areas = {}
    groups = {}
    by_label = {}
    for p, g in zip(d["meshes"][0]["primitives"], geom):
        name = d["materials"][p["material"]]["name"]
        xyz = g[0] @ ZUP
        f = np.vstack(g[-2:])
        label = name.split(" / SGBM")[0]
        if name.startswith("Wall / "):
            group = name[7:].rsplit("_", 1)[0]
            label = group
        if name.startswith("mirror_"):
            label = name[7:]
        if name.startswith("Measured room trim / "):
            label = {"green": "Green bedroom", "peach": "Peach bedroom"}[
                name.split(" / ")[1].split()[0]
            ]
        if name.startswith("Measured / green"):
            label = "Green bedroom"
        for job, title in NAMES.items():
            if name.startswith(title + " / "):
                label = JOBS[job][0]
        if label in ROOMS and label not in EXTERIOR:
            fa, si = outside(xyz, f, WALLS)
            bad += int((fa | si).sum())
            count += len(f)
        if name.startswith("Roof / triangulated"):
            q = xyz[f]
            areas[name] = float(
                0.5
                * np.linalg.norm(
                    np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1
                ).sum()
            )
        if name.startswith(
            ("Roof /", "Five views /", "Measured room trim", "Elevation /")
        ):
            groups[name] = len(f)
    for group, rows in camera_sets().items():
        values = []
        for label, row in rows.items():
            if label == "Side wall":
                row = true_side_row(row)
            cam, ref, valid = view(corrected_row(label, row))
            im, _ = render(geom, *cam)
            score = score_image(np.asarray(im), ref, valid)[0]
            values.append(score["photo_agreement"])
        by_label[group] = float(np.median(values))
    stats = dict(
        recommended=mode,
        variants=variants,
        inside_faces=count,
        faces_crossing_measured_facades=bad,
        new_tile_surface_m2=areas,
        added_surfaces=groups,
        common_camera_medians=by_label,
        stereo_pairs={
            j: json.loads((CACHE / j / "stereo.json").read_text())["successful_pairs"]
            for j in JOBS
        },
    )
    (OUTDIR / "results.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False)
    )
    variants_order = sorted(
        variants, key=lambda k: variants[k]["mean_region_agreement"], reverse=True
    )
    lines = [
        "# Результат",
        "",
        f"[Единый дом](house_{mode}.glb) · [Облако точек](house_{mode}.ply)",
        "",
        "| Вариант | GLB | PLY | Среднее совпадение на 23 фото | На 17 участках |",
        "|---|---|---|---:|---:|",
    ]
    for k in variants_order:
        target = (
            "../house_FlexGlue_COLMAP_walkway_v4" if k == "previous" else "house_" + k
        )
        r = variants[k]
        lines.append(
            f"| {k} | [GLB]({target}.glb) | [PLY]({target}.ply) | {r['mean_photo_agreement']:.1%} | {r['mean_region_agreement']:.1%} |"
        )
    lines += [
        "",
        "Доля пикселей с абсолютной средней разницей RGB до 25 из 255. Места без поверхности входят в знаменатель. Среднее по кадрам и среднее по размеченным участкам посчитаны раздельно. Кадры выделены из той же фотосессии и исключены из новой стереооценки. Общая привязка COLMAP использует эту съёмку.",
        "",
    ]
    (OUTDIR / "results.md").write_text("\n".join(lines))
    print(mode, variants[mode], bad, count, areas, by_label, flush=True)


if __name__ == "__main__":
    export()

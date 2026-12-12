"""Render independently held-out photographs from the exported scene coordinates."""

import json
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from build import OUT, ZUP, calibration, project, holdouts, image, plan
from package import unpack, render, upright, names
from match import HERE, NPOINTS

METHODS = {
    "SIFT": "SIFT",
    "XFeat": "XFeat",
    "LoMa": "LoMa_B128",
    "FlexGlue": "FlexGlue",
}
BG = [228, 233, 235]


def view(row):
    cam = calibration(row)
    src = cam["K"].copy()
    src[:2] *= 0.4
    b, k, w, h = upright(dict(basis=cam["B"], K=src, size=(384, 288)))
    y, x = np.indices((h, w))
    ray = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3) @ np.linalg.inv(k).T
    pix, z = project(cam, ray @ b.T + cam["C"])
    xs, ys = (pix - 0.5).T.reshape(2, h, w).astype("f4")
    ref = cv.remap(image(row["n"]), xs, ys, cv.INTER_LINEAR)[:, :, ::-1].copy()
    valid = (xs >= 0) & (xs < 959) & (ys >= 0) & (ys < 719) & (z.reshape(h, w) > 0)
    if len(cam["mirror"]):
        mask = np.ones((720, 960), "u1")
        cv.fillPoly(mask, [np.rint(cam["mirror"]).astype("i4")], 0)
        valid &= cv.remap(mask, xs, ys, cv.INTER_NEAREST) > 0
    return (ZUP @ cam["C"], ZUP @ b, k, w, h), ref, valid


def overview_pose(geometry):
    eye = ZUP @ np.array([-18.0, 22.0, 14.0])
    forward = (ZUP @ np.array([0.0, 5.0, 2.4])) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    basis = np.column_stack([right, np.cross(forward, right), forward])
    cloud = np.vstack([part[0][:: max(1, len(part[0]) // 4000)] for part in geometry])
    q = (cloud - eye) @ basis
    pixels = q[:, :2] / q[:, 2:]
    lo, hi = np.quantile(pixels, [0.0003, 0.9997], axis=0)
    w, h = 600, 440
    focal = min(0.92 * w / (hi[0] - lo[0]), 0.90 * h / (hi[1] - lo[1]))
    cx, cy = np.array([w / 2, h / 2]) - focal * (lo + hi) / 2
    K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.0]])
    return eye, basis, K, w, h


VARIANTS = {
    "base": "Исходная",
    "filtered": "Фильтр глубины",
    "multiview": "Глубина из нескольких ракурсов",
    "pose": "Уточнение камер и перенос глубины",
    "multiscale": "Слияние в двух разрешениях",
}


def score_image(result, ref, valid):
    mask = valid & (result != BG).any(2)
    error = abs(result.astype("f4") - ref.astype("f4")).mean(2)
    return (
        dict(
            coverage=float(mask.sum() / valid.sum()),
            photo_agreement=float((mask & (error <= 25)).sum() / valid.sum()),
            mae=float(error[mask].mean()) if mask.any() else None,
        ),
        mask,
        error,
    )


def compare(variant="base"):
    suffix = "" if variant == "base" else "_" + variant
    rooms = plan()
    held = holdouts(rooms)
    inputs = {
        label: view(next(c for c in seq if c["n"] == held[label]))
        for label, seq in rooms.items()
    }
    extra = {
        label: view(row)
        for label, row in json.loads((HERE / "extra_views.json").read_text()).items()
    }
    independent = {}
    overall_pose = None
    overhead = {}
    rendered = {}
    scores = {}
    for method, tag in METHODS.items():
        path = OUT / f"house_{tag}_MVS{suffix}.glb"
        geom = unpack(path)
        dense_meta = json.loads((OUT / f"dense_{method}{suffix}.json").read_text())
        parts = dict(
            zip([label for label in rooms if dense_meta[label]["triangles"]], geom)
        )
        independent[method] = {}
        for label, (pose, ref, valid) in extra.items():
            im = np.asarray(render(geom, *pose)[0])
            independent[method][label] = score_image(im, ref, valid)[0]
        if overall_pose is None:
            overall_pose = overview_pose(geom)
        overhead[method] = render(geom, *overall_pose)[0]
        rendered[method] = {}
        scores[method] = {}
        for label, (pose, ref, valid) in inputs.items():
            img, _ = render(geom, *pose)
            result = np.array(img)
            metric, mask, error = score_image(result, ref, valid)
            local = (
                np.asarray(render([parts[label]], *pose)[0])
                if label in parts
                else np.broadcast_to(np.array(BG, "u1"), result.shape)
            )
            scores[method][label] = dict(
                frame=held[label],
                local_photo_agreement=score_image(local, ref, valid)[0][
                    "photo_agreement"
                ],
                **metric,
            )
            rendered[method][label] = (result, mask, error)
        del geom
    for label in rooms:
        common = np.logical_and.reduce([rendered[m][label][1] for m in METHODS])
        for method in METHODS:
            scores[method][label]["common_mae"] = (
                float(rendered[method][label][2][common].mean())
                if common.any()
                else None
            )
    labels = ["Entrance", "Bay windows", "Bathroom", "Bathroom window"]
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    overview = Image.new("RGB", (1200, 944), "white")
    labels_draw = ImageDraw.Draw(overview)
    for index, (method, im) in enumerate(overhead.items()):
        x, y = index % 2 * 600, index // 2 * 472
        labels_draw.text((x + 12, y + 4), method, font=font, fill="#182229")
        overview.paste(im, (x, y + 30))
    overview.save(OUT / f"house_overviews{suffix}.jpg", quality=94)
    canvas = Image.new(
        "RGB", ((len(METHODS) + 1) * 310, 48 + len(labels) * 342), "white"
    )
    draw = ImageDraw.Draw(canvas)
    for i, title in enumerate(["Контрольное фото", *METHODS]):
        draw.text((i * 310 + 12, 12), title, font=font, fill="#182229")
    for j, label in enumerate(labels):
        y = 46 + j * 342
        cols = [inputs[label][1]] + [rendered[m][label][0] for m in METHODS]
        for i, col in enumerate(cols):
            im = Image.fromarray(col)
            im.thumbnail((300, 300))
            canvas.paste(
                im, (i * 310 + (310 - im.width) // 2, y + (300 - im.height) // 2)
            )
            caption = (
                f"{names[label]} · {held[label]:05d}"
                if i == 0
                else f"Покрытие {scores[list(METHODS)[i - 1]][label]['coverage']:.1%}"
            )
            draw.text((i * 310 + 8, y + 306), caption, font=font, fill="#182229")
    canvas.save(OUT / f"facade_bath_comparison{suffix}.jpg", quality=94)
    summary = {}
    for m in METHODS:
        sparse = json.loads((OUT / f"metrics_{m}.json").read_text())
        dense = json.loads((OUT / f"dense_{m}{suffix}.json").read_text())
        summary[m] = dict(
            grid=sparse["grid"],
            keypoint_budget=NPOINTS,
            actual_keypoints=sparse.get("actual_keypoints"),
            matched_pairs_by_device=sparse.get("matched_pairs_by_device"),
            extra_agreement=float(
                np.median([s["photo_agreement"] for s in independent[m].values()])
            ),
            extra_coverage=float(
                np.median([s["coverage"] for s in independent[m].values()])
            ),
            photo_agreement=float(
                np.median([s["photo_agreement"] for s in scores[m].values()])
            ),
            third_error=sparse["third_error"],
            three_view_observations=sparse["validated"],
            dense_triangles=sum(d["triangles"] for d in dense.values()),
            surface_blocks=sum(d["triangles"] > 0 for d in dense.values()),
            held_coverage=float(np.median([s["coverage"] for s in scores[m].values()])),
            common_mae=float(
                np.median(
                    [
                        s["common_mae"]
                        for s in scores[m].values()
                        if s["common_mae"] is not None
                    ]
                )
            ),
        )
    (OUT / f"comparison{suffix}.json").write_text(
        json.dumps(
            dict(summary=summary, held_out=scores, independent=independent), indent=2
        )
    )
    print(json.dumps(summary, indent=2))


def catalog():
    rows = []
    for variant, title in VARIANTS.items():
        suffix = "" if variant == "base" else "_" + variant
        group = json.loads((OUT / f"comparison{suffix}.json").read_text())
        for method, tag in METHODS.items():
            score = group["summary"][method]
            file = f"house_{tag}_MVS{suffix}.glb"
            rows.append(
                dict(
                    method=method,
                    variant=variant,
                    title=title,
                    glb=file,
                    points=f"points_{tag}.ply",
                    **score,
                )
            )
    rows.sort(key=lambda r: r["photo_agreement"], reverse=True)
    (OUT / "all_results.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False)
    )
    results = [
        "# Реконструкция дома",
        "",
        f"Бюджет детектора — {NPOINTS} ключевых точек на кадр. На 17 контрольных фотографиях оценено совпадение цвета. Пиксель засчитывается, если в него проецируется поверхность и средняя абсолютная ошибка RGB не превышает 25 из 255. В таблице приведены медианы по кадрам. Положения камер взяты из общей съёмки COLMAP. Контрольные фотографии исключены из построения поверхности и её текстурирования.",
        "",
        "| Метод | Режим | Совпало на 17 фото | Совпало на 12 дополнительных | Покрытие 17 фото | Треугольники поверхности | Файлы |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        results.append(
            f"| {row['method']} | {row['title']} | {row['photo_agreement']:.1%} | {row['extra_agreement']:.1%} | {row['held_coverage']:.1%} | {row['dense_triangles']:,} | [GLB]({row['glb']}) · [Точки]({row['points']}) |"
        )
    details = []
    for method in METHODS:
        info = json.loads((OUT / f"metrics_{method}.json").read_text()).get(
            "actual_keypoints"
        )
        if info:
            details.append(
                f"| {method} | {info['min']} | {info['median']:.0f} | {info['max']} | {info['total']:,} |"
            )
    if details:
        results += [
            "",
            "## Фактическое число ключевых точек",
            "",
            "| Метод | Мин. | Медиана | Макс. | Всего на 323 кадрах |",
            "|---|---:|---:|---:|---:|",
            *details,
        ]
    results += [
        "",
        "Исходные модели собраны многовидовым стерео при ширине кадра 480 пикселей. В вариантах с фильтрами ширина составляет 640 пикселей, размер атласа увеличен до 2304. Фильтр удаляет глубины без локальной поддержки. Вариант с переносом использует измерения минимум двух других камер с проверкой видимости и цвета. В варианте с уточнением камер поправка принимается, когда уменьшается ошибка проекции на отложенных точках этого кадра. Контрольные фотографии сохраняют исходные позы. При слиянии в двух разрешениях более крупные ячейки добавляют поверхность в пропусках мелкой сетки при поддержке глубинами минимум двух камер. Во все модели включены три измеренные плоскости зеркал.",
        "",
        "## Контрольные ракурсы",
        "",
    ]
    for v, title in VARIANTS.items():
        suffix = "" if v == "base" else "_" + v
        results.append(
            f"- {title} · [фасад и ванная](facade_bath_comparison{suffix}.jpg) · [общий вид](house_overviews{suffix}.jpg)"
        )
    (OUT / "results.md").write_text(chr(10).join(results) + chr(10))


if __name__ == "__main__":
    import sys
    from match import DEVICE

    if "--all" in sys.argv or DEVICE == "cuda":
        from stereo_house import dense_many

        for variant in VARIANTS:
            dense_many(list(METHODS), variant)
            compare(variant)
        catalog()
        from merge_best import merge

        merge()
    else:
        compare()

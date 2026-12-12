"""Index the physical GLB/PLY outputs and their independently measured image scores."""

import json
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from common import DEST, OUT, BASE, CACHE_ROOT, PREVIOUS, ZUP, ROOMS
from check_runs import ply
from side_checks import source
from figures import font
from sweep import METHODS, directory


def summary():
    load = lambda f: json.loads((DEST / f).read_text())
    name = "house_FlexGlue_COLMAP_walkway_v4"
    scores = load("common_camera_scores.json")
    v4 = load(name + "_checked.json")
    old = load(Path(PREVIOUS).stem + "_checked.json")
    side = load("exported_walkway.json")[name]
    independently = load("walkway_second_component.json")
    survey = load("guided_survey.json")

    def density(d):
        return d["walls"]["west_side"]["surface_samples_per_m2"]

    def pretty(i):
        return f"{i:,}".replace(",", " ")

    best = load(name + "_west_views.json")
    report = [
        "# Реконструкция дома по фотографиям",
        "",
        f"Для осмотра дома откройте [итоговую сетку FlexGlue MVS и COLMAP]({name}.glb) или [цветное облако]({name}.ply). В сетке {pretty(v4['triangles'])} треугольников, в облаке {pretty(v4['points'])} точек. В файле сохранены ракурсы «Дорожка · кадр 84», «Дорожка · кадр 91» и «Дорожка · кадр 97».",
        "",
        "[Сравнение с исходными фотографиями](walkway_before_after.jpg) · [Общий вид и разрезы этажей](house_overview_sections.jpg) · [Облако Dense SGBM](sgbm_points_preview.jpg)",
        "",
        "## Стена вдоль левой дорожки",
        "",
        "Причина двойного окна и заваленного цоколя прослеживалась до локальной системы камер Side wall. Её поворот относительно системы входа составлял 17,08°. В v3 заново привязаны исходная сетка блока, камеры, дорожка и оконный проём. В v4 дополнительно восстановлены мощение и предметы у цоколя по фактическим картам глубины, а внутри измеренных стёкол удалены конфликтующие треугольники.",
        "",
        f"В итоговой сетке {side['area_m2']:.2f} м² подтверждённой плоской штукатурки на протяжении {side['extent'][1][1] - side['extent'][0][1]:.2f} м. Угол к уличной стене {side['front_corner_angle_deg']:.2f}°. Расчёт с разрешённым наклоном в отдельной компоненте COLMAP из проекта дал {independently['estimated_tilt_deg']:.2f}° от вертикали. У {independently['distinct_surface_samples']} пространственно прореженных контрольных точек медианное расстояние до плоскости составило {100 * independently['median_distance_to_exported_wall_m']:.2f} см. Единица длины наследуется от фотопривязки дома по дверному проёму.",
        "",
        f"На одной и той же боковой проекции площадью {v4['walls']['west_side']['area_m2']:.2f} м² плотность выросла с {density(old):.0f} до {density(v4):.0f} занятых ячеек 1,5 см на м². В расчёт входят точки цвета штукатурки в пределах 4,5 см от стены. Покрытие ячеек 10 см выросло с {old['walls']['west_side']['coverage_10cm']:.1%} до {v4['walls']['west_side']['coverage_10cm']:.1%}. Прямоугольник измерения включает оконные проёмы и участки со слабым обзором.",
        "",
        f"На кадрах 91, 97 и 102 модель покрывает соответственно "
        + ", ".join(f"{v['coverage']:.1%}" for v in best.values())
        + " контрольной области штукатурки. Цвет совпал в пределах порога соответственно на "
        + ", ".join(f"{v['photo_agreement']:.1%}" for v in best.values())
        + " площади. На кадре 91 сильнее влияют ветки, освещение и тени. [Проверка трёх ракурсов]("
        + name
        + "_west_views.json).",
        "",
        f"У {pretty(v4['interior_faces'])} проверенных внутренних треугольников в итоговом GLB пересечения с измеренной уличной и боковой границей отсутствуют. Это проверка конкретных границ фасада. У входа, на верхних стенах и на дальних скатах сохраняются участки без уверенной глубины.",
        "",
        "## Сравнение прогонов",
        "",
        "Оба столбца процентов показывают медиану доли пикселей исходного кадра, совпавших с рендером по цвету (средняя абсолютная разница RGB до 25 из 255). Знаменатель включает пробелы модели. Все методы сравнивались в одних позах камер. Первые 17 фотографий служили контролем отдельных блоков, ещё 12 фотографий использованы для общей оценки. Они принадлежат той же съёмке и могут участвовать в исходной разреженной привязке.",
        "",
        "| Сохранённый прогон | Точек в PLY | 17 фото | 12 дополнительных фото | Сетка | Точки |",
        "|---|---:|---:|---:|---|---|",
    ]
    runs = {}
    for file in sorted(DEST.glob("house*.glb")):
        d = load(file.stem + "_checked.json")
        method = next((m for m in METHODS if m in file.name), "")
        display = {"LoMa": "LoMa-B128", "FlexGlue": "FlexGlue", "XFeatStar": "XFeat*"}[
            method
        ]
        mode = (
            "Мощение и стекло"
            if file.stem.endswith("_v4")
            else "Привязка бокового блока"
            if file.stem.endswith("_v3")
            else "Поиск по позам и LoFTR"
            if file.stem.endswith("guided")
            else "Дополнительная съёмка дорожки"
            if file.stem.endswith("walkway")
            else "Плоскости и проёмы"
            if file.stem.endswith("walls")
            else "Dense SGBM + TSDF"
        )
        sc = scores[file.name]
        runs[file.name] = dict(
            method=display,
            mode=mode,
            ply=file.with_suffix(".ply").name,
            points=d["points"],
            triangles=d["triangles"],
            control17=sc["control17_site_median"],
            extra12=sc["extra12_site_median"],
            crossing=d["crossing_boundary"],
        )
    for glb, r in sorted(runs.items(), key=lambda x: -x[1]["extra12"]):
        report.append(
            f"| {r['method']} · {r['mode']} | {pretty(r['points'])} | {r['control17']:.2%} | {r['extra12']:.2%} | [GLB]({glb}) | [PLY]({r['ply']}) |"
        )
    base = load("sgbm_baseline_checked.json")
    report.extend(
        [
            f"| SIFT + Dense SGBM · слияние по парам | {pretty(base['fused_ply_points'])} | — | — | [GLB с точками](Dense_SGBM_pairs.glb) | [PLY](Dense_SGBM_pairs.ply) |",
            "",
            f"До этой серии облако содержало {pretty(old['points'])} точек, совпадение на 12 фотографиях составляло {scores[PREVIOUS]['extra12_site_median']:.2%}. [Предыдущая модель](../{PREVIOUS}) · [20 более ранних вариантов](../registered_variants/results.md).",
            "",
            "В трёх вариантах TSDF каждая сетка заново получена из карт SGBM 960 × 720 с объёмным слиянием. В вариантах со стенами используется общая ранее зарегистрированная основа интерьера. Новые карты, цветовые наблюдения и поверхности соответствуют указанному матчу. Поэтому сравнение характеризует эти конвейеры на данном доме.",
            "",
            f"Отдельное облако Dense SGBM содержит наблюдения из {base['contributing_pairs']} стереопар. Воксели 2 см сохранялись при совпадении минимум двух различных пар. Изолированные точки отсеяны по восьми соседям. Для этой модели оставлены обе версии цветного облака. Фотометрические оценки в таблице относятся к треугольным сеткам.",
            "",
            "## Что использовано из материалов",
            "",
            "В шаблоне второй домашней работы разделы калибровки и SfM оставлены для заполнения. Сохранённый пример Dense SGBM находится в соседнем семинаре. Для фонтана в нём получено 15 147 разреженных и 347 360 плотных точек после слияния восьми пар. На доме использованы ректификация, проверка диспаратности, слияние по нескольким парам и фильтр выбросов. [Домашняя работа 2](../../../../../seminars/5_SfM/HW_2.ipynb) · [Семинар с результатами](../../../../../seminars/5_SfM/S5_SfM.ipynb).",
            "",
            "В лекции 5, слайд 46, трек проверяют гипотезами по парам лучей. В лекции 12, слайды 21–24, глубину сверяют с другими камерами перед слиянием. На доме применены проверка лучей, робастная оценка плоскости, отбор по параллаксу и обратная проекция. [Лекция 5](../../../../../lectures/5_MatchingSfM/3DCVG_2026_Lecture05.pdf) · [Лекция 12](../../../../3DCVG_2026_Lecture12_MVS.pdf).",
            "",
            "У House2Mesh проверена идея сравнивать оценку камер и способ слияния на одной съёмке. У kspipe — добавлять к последовательным кадрам пары с подходящими центрами и направлениями камер, затем уточнять наблюдения до повторной триангуляции. Для дорожки реализованы собственный отбор пар, субпиксельное отслеживание в соседних ракурсах с обратной проверкой и проверка поправок поз на отложенных треках. Из 30 поз принят один локальный сдвиг. Для общего поворота использованы общие зарегистрированные камеры. [Результаты House2Mesh](https://github.com/ArthurGaleev/house2mesh/blob/main/docs/results.md) · [Конвейер kspipe](https://github.com/bulatko/kspipe/blob/master/docs/PIPELINE.md).",
            "",
            "LoFTR добавил геометрически проверенные соответствия на дорожке. Пространственный и последовательный поиск проверил 49 кандидатов, стереослияние использовало 102 пары. Для перехода с кадра 103 на 104 общий SfM показывал скачок камеры примерно на 6,9 м. Независимые совпадения не подтвердили новую привязку этого перехода. Геометрия после разрыва не использована для продолжения стены.",
            "",
            "Три зеркала и три фасадных окна привязаны по наблюдениям рам. По положению плоскости и границе проёма отсеивалась геометрия за отражением. В GLB на стекле и зеркалах сохранён вид из исходной фотографии. Отражение на фототекстуре остаётся статичным при движении камеры. Геометрия включает видимые участки фронтона и карниз, сверху у крыши сохраняются пробелы.",
            "",
            "LoMa-B128 и FlexGlue опираются на соответствия предыдущего запуска RTX 4070 с лимитом 4096 ключевых точек. XFeat* использует 4096 кандидатов и уточняет пары полуплотно. LoFTR работает без детектора ключевых точек. Стерео 960 × 720, фильтрация, упаковка и проверка текущей серии выполнены на CPU параллельно. [LoMa](https://github.com/davnords/LoMa) · [FlexGlue](https://github.com/cvg/FlexGlue) · [XFeat](https://github.com/verlab/accelerated_features).",
            "",
            "[Общая поза камер и фотометрические оценки](common_camera_scores.json) · [Независимая компонента COLMAP](walkway_second_component.json) · [Проверка геометрии экспортированного GLB](exported_walkway.json) · [Проверка пересечений]("
            + name
            + "_checked.json).",
        ]
    )
    # Generated markup contains relative references from the real output directory.
    (DEST / "results.md").write_text("\n".join(report) + "\n")
    (DEST / "runs.json").write_text(
        json.dumps(
            {"recommended": name + ".glb", "meshes": runs, "sgbm_pairs": base},
            indent=2,
            ensure_ascii=False,
        )
    )
    stereo = {
        m: {l: json.loads((directory(m, l) / "native.json").read_text()) for l in ROOMS}
        for m in METHODS
    }
    (DEST / "stereo_runs.json").write_text(json.dumps(stereo, separators=(",", ":")))


def points_preview():
    v = ply(DEST / "Dense_SGBM_pairs.ply")
    w = v["xyz"] @ ZUP.T
    out = Image.new("RGB", (960, 440), "#f4f3ef")
    d = ImageDraw.Draw(out)
    d.text(
        (14, 9),
        "Dense SGBM · облако по стереопарам",
        font=font(23, True),
        fill="#162e3a",
    )
    from check_runs import camera_sets, true_side_row
    from compare import view

    choices = [
        ("Левый угол", view(true_side_row(camera_sets()["facade3"]["Side wall"]))[0]),
        ("Вход", view(camera_sets()["extra12"]["Entrance"])[0]),
        ("Гостиная", view(camera_sets()["extra12"]["Sitting room"])[0]),
    ]
    for i, (tag, (c, b, k, width, h)) in enumerate(choices):
        q = (w - c) @ b
        z = q[:, 2]
        p = q @ k.T
        xy = np.rint(p[:, :2] / np.maximum(0.05, z[:, None])).astype("i4")
        x, y = xy.T
        good = (z > 0.10) & (x > 0) & (x < width - 1) & (y > 0) & (y < h - 1)
        ids = np.flatnonzero(good)
        order = ids[np.argsort(z[ids])[::-1]]
        rgb = np.full((h, width, 3), [228, 233, 235], "u1")
        rgb[y[order], x[order]] = v["rgb"][order]
        im = Image.fromarray(rgb)
        im.thumbnail((308, 355))
        out.paste(im, (i * 320 + 10 + (300 - im.width) // 2, 71))
        d.text((i * 320 + 12, 44), tag, font=font(16), fill="#233d48")
    out.save(DEST / "sgbm_points_preview.jpg", quality=93)


if __name__ == "__main__":
    summary()
    points_preview()

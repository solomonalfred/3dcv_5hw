"""Pack independently measured room patches, then check on unused photographs."""

import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from build import CACHE, CONTROLS, HERE, OUT, SIZE, Scene, calibration, holdouts, plan
from room_bounds import clip
from package import camera, names, unpack, render
from compare import VARIANTS, view, score_image


def merge():
    rooms = plan()
    held = holdouts(rooms)
    scene = Scene("Покадровый выбор поверхностей")
    rank = json.loads((OUT / "all_results.json").read_text())
    groups = {
        v: json.loads(
            (
                OUT / ("comparison" + ("" if v == "base" else "_" + v) + ".json")
            ).read_text()
        )
        for v in VARIANTS
    }
    choices = {}
    for label, rows in rooms.items():

        def score(row):
            return groups[row["variant"]]["held_out"][row["method"]][label][
                "local_photo_agreement"
            ]

        chosen = max(rank, key=score)
        method, variant = chosen["method"], chosen["variant"]
        suffix = "" if variant == "base" else "_" + variant
        path = CACHE / ("dense" + suffix) / method / label / "mesh.npz"
        if not path.exists():
            continue
        with np.load(path) as f:
            w = f["world"]
            faces = clip(label, w, f["faces"])
            if not len(faces):
                continue
            ids, ix = np.unique(faces, return_inverse=True)
            scene.add(
                label,
                w[ids],
                ix.reshape(-1, 3),
                f["uv"][ids],
                atlas=f["atlas"].tobytes(),
                rgb=f["rgb"][ids],
            )
        ref = next(calibration(c) for c in rows if c["n"] == held[label])
        camera(
            scene.doc,
            label,
            dict(basis=ref["B"], center=ref["C"], size=SIZE, K=ref["K"]),
        )
        choices[label] = dict(
            method=method,
            variant=variant,
            triangles=len(faces),
            selection_score=score(chosen),
        )
    for poly in CONTROLS["mirrors"]:
        scene.add(
            "Измеренное зеркало", np.asarray(poly), np.array([[0, 1, 2], [0, 2, 3]])
        )
    file = OUT / "house_selected_blocks.glb"
    scene.write(file)
    del scene
    extra = json.loads((HERE / "extra_views.json").read_text())
    validation = {}
    images = {}
    labels = ["Entrance", "Bay windows", "Bathroom", "Kitchen"]
    for title, path in [
        ("Один метод", OUT / rank[0]["glb"]),
        ("Сборка по участкам", file),
    ]:
        geom = unpack(path)
        scores = {}
        for label, row in extra.items():
            pose, ref, valid = view(row)
            result = render(geom, *pose)[0]
            m, _, _ = score_image(np.asarray(result), ref, valid)
            scores[label] = dict(frame=row["n"], **m)
            if label in labels:
                images[label, title] = result
                images[label, "Фото"] = Image.fromarray(ref)
        validation[title] = dict(
            views=scores,
            agreement=float(np.median([v["photo_agreement"] for v in scores.values()])),
            coverage=float(np.median([v["coverage"] for v in scores.values()])),
        )
        del geom
    report = dict(
        single=rank[0]["glb"], hybrid=file.name, regions=choices, validation=validation
    )
    (OUT / "block_selection.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    sheet = Image.new("RGB", (1080, 376 * len(labels) + 40), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    for i, title in enumerate(["Фото", "Один метод", "Сборка по участкам"]):
        draw.text((i * 360 + 10, 8), title, font=font, fill="#182229")
        for j, label in enumerate(labels):
            im = images[label, title].copy()
            im.thumbnail((348, 336))
            y = 40 + 376 * j
            sheet.paste(
                im, (360 * i + (360 - im.width) // 2, y + (336 - im.height) // 2)
            )
            text = (
                names[label] + " · " + str(extra[label]["n"])
                if title == "Фото"
                else f"Совпало {validation[title]['views'][label]['photo_agreement']:.1%}"
            )
            draw.text((360 * i + 10, y + 338), text, font=font, fill="#182229")
    sheet.save(OUT / "independent_views.jpg", quality=94)
    extra_text = [
        "",
        "## Сборка по участкам",
        "",
        f"В общей системе координат сохранены поверхности {len(choices)} участков. Для каждого участка вариант выбран по одному из 17 контрольных кадров. На отдельной серии из {len(extra)} фотографий совпадение цвета составило {validation['Сборка по участкам']['agreement']:.1%} у сборной модели и {validation['Один метод']['agreement']:.1%} у лучшего единого режима.",
        "",
        "[Сборная модель](house_selected_blocks.glb) · [Независимые ракурсы](independent_views.jpg) · [Метод по каждому участку](block_selection.json)",
    ]
    with (OUT / "results.md").open("a") as out:
        out.write(chr(10).join(extra_text) + chr(10))
    print(
        "Independent evaluation",
        [(t, v["agreement"], v["coverage"]) for t, v in validation.items()],
        flush=True,
    )

"""Reopen the delivered GLB, check the street boundary and render comparable views."""

import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rebuild import OUT, BASE, FILE, EXTERIOR, outside, transform
from build import ZUP, plan
from compare import score_image, view
from package import unpack, render, read
from reconstruct import save


def plan_figure(axes, layers, walls):
    colors = {"Living room": "#038080", "Peach bedroom": "#b94977"}
    for ax, floor in zip(axes, ("Living room", "Peach bedroom")):
        for name, part in layers:
            if name in EXTERIOR or name.startswith(("Измеренное", "Фасад")):
                continue
            w = part[0] @ ZUP
            band = (
                (w[:, 2] > 0) & (w[:, 2] < 2.8)
                if floor == "Living room"
                else (w[:, 2] > 3.43) & (w[:, 2] < 6.9)
            )
            if name != floor and np.any(band):
                pts = w[band][::25]
                ax.scatter(
                    pts[:, 0], pts[:, 1], s=0.7, color="#babfc3", rasterized=True
                )
        for name, part in layers:
            if name == floor:
                w = part[0] @ ZUP
                ax.scatter(
                    w[::4, 0],
                    w[::4, 1],
                    s=1,
                    color=colors[name],
                    alpha=0.68,
                    rasterized=True,
                )
        x0 = walls["porch_left"]["xy"][0]
        x1 = walls["porch_right"]["xy"][0]

        if floor == "Peach bedroom":
            x0, x1 = walls["upper_gable"]["left_x"], walls["upper_gable"]["right_x"]

        def y(x, tag):
            pl = walls[tag]
            a, b = pl["normal"]
            return (pl["offset"] - a * x) / b

        x = [-8.05, x0, x0, x1, x1, walls["east_corner"]["xy"][0]]
        tags = [
            "west_front",
            "west_front",
            "porch",
            "porch",
            "east_front",
            "east_front",
        ]
        ax.plot(x, [y(v, k) for v, k in zip(x, tags)], color="#be641b", lw=2.2)
        ax.plot([-0.63, 0.63], [0, 0], color="#142941", lw=4)
        ax.set_xlim(-9.4, 10.7)
        ax.set_ylim(-4, 12.7)
        ax.set_aspect("equal")
        ax.grid(alpha=0.14)
        ax.set_xlabel("м")
        ax.set_ylabel("м")


def main():
    report = json.loads((OUT / "yellow_facade_alignment.json").read_text())
    extra = json.loads((BASE / "extra_views.json").read_text())
    rooms = plan()
    rows = [
        extra["Entrance"],
        next(r for r in rooms["Front return"] if r["n"] == 273),
        report["registration"]["Living room"]["hall_view"],
    ]
    headings = [
        "Жёлтый фасад · кадр 23",
        "Правое крыло · кадр 273",
        "Дверь в большую гостиную · кадр 350",
    ]
    images = [view(r) for r in rows]
    sheet = Image.new("RGB", (960, 3 * 413 + 46), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    for i, tag in enumerate(["Фотография", "До привязки", "После привязки"]):
        draw.text((i * 320 + 12, 12), tag, font=font, fill="#142941")
    for j, ((_, ref, valid), heading) in enumerate(zip(images, headings)):
        y = 46 + j * 413
        draw.text((12, y), heading, font=font, fill="#142941")
        im = Image.fromarray(ref)
        sheet.paste(im, (16, y + 25))
    fig, ax = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    checks = {}
    cloud = []
    for i, name in enumerate((report["source"], FILE)):
        path = OUT / name
        d, _ = read(path)
        del _
        labels = [
            d["materials"][p["material"]]["name"] for p in d["meshes"][0]["primitives"]
        ]
        geometry = unpack(path)
        assert len(labels) == len(geometry)
        chunks = list(zip(labels, geometry))
        plan_figure(ax[i], chunks, report["walls"])
        for a, label in zip(ax[i], ("Большая гостиная", "Верхняя спальня")):
            a.set_title(("До" if i == 0 else "После") + " · " + label)
        angles = {}
        independent = {}
        counts = {}
        for j, (pose, ref, valid) in enumerate(images):
            im, coverage = render(geometry, *pose)
            sheet.paste(im, ((i + 1) * 320 + 16, 46 + j * 413 + 25))
            angles[rows[j]["n"]] = score_image(np.asarray(im), ref, valid)[0]
        for label, row in extra.items():
            row = dict(row)
            if i == 1 and label in report["registration"]:
                reg = report["registration"][label]
                row["center"] = transform(np.array(row["center"]), reg)
                row["basis"] = np.array(reg["rotation"]) @ row["basis"]
            pose, ref, valid = view(row)
            im, _ = render(geometry, *pose)
            independent[label] = score_image(np.asarray(im), ref, valid)[0]
        for tag, (xyz, uv, col, tex, ft, fc) in chunks:
            w = xyz @ ZUP
            faces = np.vstack([ft, fc])
            if tag in rooms and tag not in EXTERIOR:
                front, other = outside(w, faces, report["walls"])
                counts[tag] = dict(
                    faces=len(faces),
                    front=int(front.sum()),
                    outside=int((front | other).sum()),
                )
                if i:
                    assert not np.any(front | other), tag
            if i:
                if tex.size:
                    ix = np.clip(
                        (uv[:, 0] * tex.shape[1]).astype(int), 0, tex.shape[1] - 1
                    )
                    iy = np.clip(
                        (uv[:, 1] * tex.shape[0]).astype(int), 0, tex.shape[0] - 1
                    )
                    colors = tex[iy, ix].copy()
                    untextured = (col < 0.99999).any(1)
                    rgb = col[untextured]
                    colors[untextured] = (
                        np.rint(
                            255
                            * np.where(
                                rgb <= 0.0031308,
                                12.92 * rgb,
                                1.055 * rgb ** (1 / 2.4) - 0.055,
                            )
                        )
                        .clip(0, 255)
                        .astype("u1")
                    )
                else:
                    colors = np.full((len(w), 3), 155, "u1")
                cloud.append((w, colors))
        checks[name] = dict(
            views=angles,
            independent=independent,
            rooms=counts,
            inside_faces=sum(x["faces"] for x in counts.values()),
            crossing_front=sum(x["front"] for x in counts.values()),
            crossing_boundary=sum(x["outside"] for x in counts.values()),
            median_agreement_12=float(
                np.median([v["photo_agreement"] for v in independent.values()])
            ),
            cameras=len(d["cameras"]),
            mirror_quads=sum(n.startswith("Измеренное") for n in labels),
        )
        del geometry, chunks
    fig.suptitle("Положение комнат относительно уличного фасада", fontsize=18)
    from matplotlib.lines import Line2D

    ax[0, 0].legend(
        handles=[
            Line2D([0], [0], color="#be641b", lw=2, label="Измеренная лицевая стена"),
            Line2D([0], [0], color="#142941", lw=4, label="Входная дверь"),
        ],
        loc="upper left",
        fontsize=8,
    )
    fig.savefig(OUT / "yellow_facade_plan.png", dpi=150)
    plt.close(fig)
    sheet.save(OUT / "yellow_facade_before_after.jpg", quality=95)
    save(OUT / "house_yellow_facade_registered.ply", cloud, 0.015)
    (OUT / "yellow_facade_verification.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False)
    )
    for k, v in checks.items():
        print(
            k,
            v["crossing_front"],
            v["crossing_boundary"],
            v["median_agreement_12"],
            v["views"],
            flush=True,
        )


if __name__ == "__main__":
    main()

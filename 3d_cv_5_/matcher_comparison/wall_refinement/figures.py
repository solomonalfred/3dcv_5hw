"""Generate photo comparisons and cutaways by rasterizing the delivered house."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import DEST, OUT, PREVIOUS, ZUP, unpack, render


def font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
        size,
    )


def comparison(stem):
    views = DEST / "views"
    old = Path(PREVIOUS).stem
    ns = [91, 97, 102, 4, 23, 367]
    out = Image.new("RGB", (310 * 3 + 32, 6 * 262 + 78), "#f4f3ef")
    d = ImageDraw.Draw(out)
    d.text((14, 9), "Проверка по фотографиям", font=font(25, True), fill="#182f3a")
    for j, title in enumerate(
        ["Исходная фотография", "Предыдущая модель", "Исправленная модель"]
    ):
        d.text((18 + j * 310, 48), title, font=font(18), fill="#233d48")
    for i, (n, title) in enumerate(
        zip(
            ns,
            [
                "Стена вдоль дорожки",
                "Окно на боковой стене",
                "Штукатурка у окна",
                "Фронтон",
                "Вход с улицы",
                "Большая гостиная",
            ],
        )
    ):
        y = 76 + i * 262
        d.text((18, y), f"{title} · кадр {n}", font=font(16, True), fill="#233d48")
        for j, k in enumerate(["photo", old, stem]):
            im = Image.open(views / f"{k}_{n}.jpg")
            im.thumbnail((300, 232))
            out.paste(im, (14 + j * 310 + (300 - im.width) // 2, y + 24))
    out.save(DEST / "walkway_before_after.jpg", quality=93)


def pose(eye, look, box, w=640, h=520):
    center = ZUP @ np.asarray(eye)
    target = ZUP @ np.asarray(look)
    front = target - center
    front /= np.linalg.norm(front)
    right = np.cross(front, [0, 1, 0])
    right /= np.linalg.norm(right)
    down = np.cross(front, right)
    basis = np.c_[right, down, front]
    corners = (
        np.array([[x, y, z] for x in box[0] for y in box[1] for z in box[2]]) @ ZUP.T
    )
    q = (corners - center) @ basis
    uv = q[:, :2] / q[:, 2:]
    lo, hi = uv.min(0), uv.max(0)
    f = min(w / (hi - lo)[0], h / (hi - lo)[1]) * 0.96
    pix = np.array([w / 2, h / 2]) - f * (lo + hi) / 2
    return center, basis, np.array([[f, 0, pix[0]], [0, f, pix[1]], [0, 0, 1]]), w, h


def overview(stem):
    geom = unpack(DEST / (stem + ".glb"))

    def clip(part, z0, z1):
        xyz, uv, col, tex, ft, fc = part
        z = xyz[:, 1]

        def cut(f):
            return np.ascontiguousarray(f[(z[f].min(1) > z0) & (z[f].max(1) < z1)])

        return (xyz, uv, col, tex, cut(ft), cut(fc))

    scene1 = [clip(p, -1.0, 8.5) for p in geom]
    lower = [clip(p, -0.4, 2.55) for p in geom]
    upper = [clip(p, 3.2, 5.75) for p in geom]
    out = Image.new("RGB", (1164, 924), "#f4f3ef")
    d = ImageDraw.Draw(out)
    d.text(
        (16, 8), "Дом в общей системе координат", font=font(26, True), fill="#162e3a"
    )
    for i, (title, g, cam) in enumerate(
        [
            (
                "Фасад и левая стена",
                scene1,
                pose(
                    [-22.0, -28.0, 13.0],
                    [0, 4, 2.6],
                    [[-8.5, 9.3], [-1.0, 12.0], [-0.2, 8.15]],
                    560,
                    396,
                ),
            ),
            (
                "Вид вдоль дорожки",
                scene1,
                pose(
                    [-18.0, -7.0, 5.8],
                    [-8.0, 4.0, 2.2],
                    [[-8.9, -7.3], [1.5, 9.5], [0.0, 6.5]],
                    560,
                    396,
                ),
            ),
            (
                "Первый этаж в разрезе",
                lower,
                pose(
                    [-12.0, -21.0, 39.0],
                    [0, 6, 1],
                    [[-8.5, 9], [-0.4, 13.0], [-0.3, 2.55]],
                    560,
                    396,
                ),
            ),
            (
                "Верхний этаж в разрезе",
                upper,
                pose(
                    [-12.0, -21.0, 42.0],
                    [0, 6, 4.7],
                    [[-8.5, 9], [-0.4, 13.0], [3.2, 5.75]],
                    560,
                    396,
                ),
            ),
        ]
    ):
        im, _ = render(g, *cam)
        x = 14 + (i % 2) * 576
        y = 52 + (i // 2) * 430
        d.text((x, y), title, font=font(17), fill="#233d48")
        out.paste(im, (x, y + 25))
    out.save(DEST / "house_overview_sections.jpg", quality=94)


if __name__ == "__main__":
    import sys

    comparison(sys.argv[1])
    overview(sys.argv[1])

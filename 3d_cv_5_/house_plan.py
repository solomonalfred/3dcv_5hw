"""Plan and elevation of the exported photographic mesh."""

import json
import struct
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reconstruct import HERE


def draw(path):
    with path.open("rb") as f:
        f.seek(12)
        size, _ = struct.unpack("<I4s", f.read(8))
        doc = json.loads(f.read(size))
        f.read(8)
        blob = f.read()
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), layout="constrained")
    styles = [
        ("Дом", "#68767d"),
        ("Дворовый фасад", "#c57321"),
        ("Ванная", "#007785"),
        ("Вход в ванную со стороны площадки", "#922e62"),
    ]
    seen = set()
    for prim in doc["meshes"][0]["primitives"]:
        mat = doc["materials"][prim["material"]]["pbrMetallicRoughness"]
        if "baseColorTexture" not in mat:
            continue
        image = doc["textures"][mat["baseColorTexture"]["index"]]["source"]
        n = int(doc["images"][image]["name"].split()[1])
        a = doc["accessors"][prim["attributes"]["POSITION"]]
        v = doc["bufferViews"][a["bufferView"]]
        xyz = np.frombuffer(blob, "<f4", a["count"] * 3, v["byteOffset"]).reshape(-1, 3)
        group = (
            3
            if 925 <= n <= 929
            else 2
            if 952 <= n <= 962
            else 1
            if 115 <= n <= 203
            else 0
        )
        pts = xyz[:: max(1, len(xyz) // 1500)]
        label, color = styles[group]
        for ax, i in zip(axes, [2, 1]):
            ax.scatter(
                pts[:, 0],
                pts[:, i] * (-1 if i == 2 else 1),
                s=0.5,
                c=color,
                alpha=0.55 if group else 0.16,
                zorder=1 + group,
                label=label if group not in seen else None,
                linewidths=0,
            )
        seen.add(group)
    for ax, title, y, ylim in zip(
        axes,
        ["План", "Вид со стороны входа"],
        ["Y, м", "Высота, м"],
        [(-8, 23), (-3, 12)],
    ):
        ax.set(
            title=title,
            xlabel="X, м",
            ylabel=y,
            xlim=(-14, 13),
            ylim=ylim,
            aspect="equal",
        )
        ax.grid(alpha=0.15)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.18), markerscale=6
    )
    fig.savefig(HERE / "house_plan.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(HERE / "house.glb")

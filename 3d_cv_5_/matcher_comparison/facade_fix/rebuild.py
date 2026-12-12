"""Pack the independently registered rooms, measured facade and mirror quads."""

import json
import os
import sys
from pathlib import Path
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUTPUT = BASE / "gpu/points_4096"
os.environ.setdefault("HOUSE_POINTS", "4096")
os.environ.setdefault("HOUSE_OUTPUT", str(OUTPUT))
os.environ.setdefault("HOUSE_CACHE", "/tmp/house_matchers/run_cuda_4096")
sys.path.insert(0, str(BASE))
from build import Scene, CONTROLS, CACHE, OUT, SIZE, calibration, plan, holdouts
from room_bounds import clip
from package import camera
from door_registration import register
from bedroom import register_bedroom
from walls import fit
from front_texture import add_patches

EXTERIOR = {"Entrance", "Front return", "Bay windows", "Side wall"}
FILE = "house_yellow_facade_registered.glb"


def transform(vertices, reg):
    return reg["scale"] * vertices @ np.array(reg["rotation"]).T + reg["translation"]


def clearance(xy, plane):
    return xy @ plane["normal"] - plane["offset"]


def facade_distance(xy, walls):
    x = xy[:, 0]
    return np.select(
        [x < walls["porch_left"]["xy"][0], x > walls["porch_right"]["xy"][0]],
        [clearance(xy, walls["west_front"]), clearance(xy, walls["east_front"])],
        default=clearance(xy, walls["porch"]),
    )


def outside(world, faces, walls):
    xy = world[:, :2]
    front = facade_distance(xy, walls)
    side = walls["west_side"]
    # The east side follows the measured outer front corner and the longitudinal
    # axis of the west wall. Only the street end of the east wall was registered.
    east = (np.array(walls["east_corner"]["xy"]) - xy) @ side["normal"]
    bad_front = (front[faces] < 0).any(1)
    for edge, wing in [("porch_left", "west_front"), ("porch_right", "east_front")]:
        cut = walls[edge]["xy"][0]
        x = xy[:, 0]
        cross = (x[faces].min(1) < cut) & (x[faces].max(1) > cut)
        rows = np.flatnonzero(cross)
        for j, k in ((0, 1), (1, 2), (2, 0)):
            p = xy[faces[rows, j]]
            q = xy[faces[rows, k]]
            split = (p[:, 0] - cut) * (q[:, 0] - cut) < 0
            d = q[split] - p[split]
            location = p[split] + d * ((cut - p[split, 0]) / d[:, 0])[:, None]
            bad_front[rows[split]] |= clearance(location, walls[wing]) < 0
    # Above the upper porch-roof junction the projecting gable is narrower.
    # Reject triangles touching a disputed strip at either gable edge.
    upper = walls["upper_gable"]
    high = world[:, 2][faces].max(1) > upper["above_z"]
    for side_mask, wing in (
        (xy[:, 0] < upper["left_x"], "west_front"),
        (xy[:, 0] > upper["right_x"], "east_front"),
    ):
        bad_front |= (
            high
            & side_mask[faces].any(1)
            & (clearance(xy, walls[wing])[faces] < 0).any(1)
        )
    return bad_front, (clearance(xy, side)[faces] < 0).any(1) | (east[faces] < 0).any(1)


def assemble(rank, corrections, walls, title):
    rooms = plan()
    held = holdouts(rooms)
    scene = Scene(title)
    stats = {}
    for label, info in rank.items():
        suffix = info["variant"]
        folder = "dense" + ("_" + suffix if suffix != "base" else "")
        with np.load(CACHE / folder / info["method"] / label / "mesh.npz") as data:
            w = data["world"]
            faces = clip(label, w, data["faces"])
            old = len(faces)
            stats[label] = dict(source=old)
            if label not in EXTERIOR:
                before, side = outside(w, faces, walls)
                stats[label].update(
                    front_before=int(before.sum()),
                    outside_before=int((before | side).sum()),
                )
                if label in corrections:
                    w = transform(w, corrections[label])
                front, other = outside(w, faces, walls)
                stats[label].update(
                    front_after_registration=int(front.sum()),
                    outside_after_registration=int((front | other).sum()),
                )
                faces = faces[~(front | other)]
                # The original storey bounds reference the shared site frame.
                if label in corrections:
                    faces = clip(label, w, faces)
                tested = outside(w, faces, walls)
                assert not np.any(tested)
                stats[label].update(front_exported=0, outside_exported=0)
            ids, ix = np.unique(faces, return_inverse=True)
            scene.add(
                label,
                w[ids],
                ix.reshape(-1, 3),
                data["uv"][ids],
                atlas=data["atlas"].tobytes(),
                rgb=data["rgb"][ids],
            )
            stats[label]["exported"] = len(faces)
        ref = calibration(next(r for r in rooms[label] if r["n"] == held[label]))
        pos, basis = ref["C"], ref["B"]
        if label in corrections:
            p = corrections[label]
            pos = transform(pos, p)
            basis = np.array(p["rotation"]) @ basis
        camera(scene.doc, label, dict(basis=basis, center=pos, size=SIZE, K=ref["K"]))
    for label, quad in zip(
        ("Sitting room", "Green bedroom", "Peach bedroom"), CONTROLS["mirrors"]
    ):
        v = np.asarray(quad)
        if label in corrections:
            v = transform(v, corrections[label])
        face = np.array([[0, 1, 2], [0, 2, 3]])
        if np.any(outside(v, face, walls)):
            raise ValueError("Mirror outside envelope: " + label)
        scene.add("Измеренное зеркало · " + label, v, face)
    return scene, stats


def build():
    cv.setNumThreads(2)
    walls = fit()
    corrections = {"Living room": register(), "Peach bedroom": register_bedroom(walls)}
    rank = json.loads((OUT / "block_selection.json").read_text())["regions"]
    scene, stats = assemble(
        rank, corrections, walls, "Фотопривязка комнат к уличному фасаду"
    )
    scene.write(OUT / "house_yellow_facade_pose_only.glb")
    patches = add_patches(scene, walls)
    scene.write(OUT / FILE)
    (OUT / "yellow_facade_alignment.json").write_text(
        json.dumps(
            dict(
                model=FILE,
                source="house_selected_blocks.glb",
                rooms=stats,
                registration=corrections,
                walls=walls,
                facade_patches=patches,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
    print(
        FILE,
        {label: (v["source"], v["exported"]) for label, v in stats.items()},
        flush=True,
    )


if __name__ == "__main__":
    build()

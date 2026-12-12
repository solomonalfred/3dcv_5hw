"""Find non-adjacent revisits by descriptor voting; verify them geometrically."""

import os
from pathlib import Path
import sqlite3
import time
import numpy as np
import pycolmap as pc

root = Path(__file__).resolve().parents[2]
work = Path(os.environ.get("HOUSE_COLMAP_WORK", "/tmp/full_house_colmap"))
while not (work / "sparse").exists():
    time.sleep(3)
db = work / "revisits.db"
with sqlite3.connect(work / "photos.db") as old, sqlite3.connect(db) as new:
    old.backup(new)
with sqlite3.connect(db) as con:
    rng = np.random.default_rng(42)
    axes = rng.normal(size=(128, 48)).astype("f4")
    axes -= axes.mean(0)
    hist = []
    names = []
    for name, count, blob in con.execute(
        "select name,rows,data from images join descriptors using(image_id) order by name"
    ):
        if blob is None or count == 0:
            continue
        desc = np.frombuffer(blob, "u1").reshape(count, -1)[::2, :128].astype("f4")
        bits = (desc @ axes > 0).reshape(-1, 4, 12)
        code = bits @ (1 << np.arange(12))
        hist.append(np.concatenate([np.bincount(v, minlength=4096) for v in code.T]))
        names.append(name)
a = np.array(hist, "f4")
a = np.log1p(a) * (1 + np.log((len(a) + 1) / (1 + (a > 0).sum(axis=0))))
a /= np.maximum(1e-8, np.linalg.norm(a, axis=1)[:, None])
score = a @ a.T
n = np.array([int(p[6:11]) for p in names])
score[abs(n[:, None] - n) < 12] = -1
pairs = set()
for i, row in enumerate(score):
    chosen = []
    for j in np.argsort(row)[::-1]:
        if all(abs(n[k] - n[j]) > 5 for k in chosen):
            chosen.append(j)
            pairs.add(tuple(sorted((names[i], names[j]))))
        if len(chosen) == 4:
            break
file = work / "revisits.txt"
file.write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))
m = pc.FeatureMatchingOptions()
m.num_threads = 8
p = pc.ImportedPairingOptions()
p.match_list_path = file
p.block_size = 96
pc.match_image_pairs(db, matching_options=m, pairing_options=p, device=pc.Device.cpu)
opts = pc.GlobalPipelineOptions()
opts.num_threads = 6
opts.min_model_size = 10
opts.mapper.global_positioning.use_gpu = False
opts.mapper.bundle_adjustment.ceres.use_gpu = False
opts.mapper.bundle_adjustment.ceres.solver_options.max_num_iterations = 45
opts.mapper.num_threads = 6
opts.random_seed = 7
out = work / "global"
out.mkdir(exist_ok=True)
models = pc.global_mapping(db, root / "3d_cv_5/photos", out, opts)
print(
    [(k, r.num_reg_images(), r.num_points3D()) for k, r in models.items()], flush=True
)

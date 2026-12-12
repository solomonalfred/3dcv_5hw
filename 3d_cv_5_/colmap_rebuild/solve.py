"""Fresh full-sequence COLMAP fit, using a common calibration per image size."""

import os
from pathlib import Path
import pycolmap as pc
from PIL import Image
from collections import defaultdict

root = Path(__file__).resolve().parents[2]
photos = root / "3d_cv_5/photos"
work = Path(os.environ.get("HOUSE_COLMAP_WORK", "/tmp/full_house_colmap"))
work.mkdir(exist_ok=True, parents=True)
db = work / "photos.db"
groups = defaultdict(list)
for path in sorted(photos.glob("*.jpg")):
    with Image.open(path) as im:
        groups[im.size].append(path.name)
e = pc.FeatureExtractionOptions()
e.num_threads = 10
e.max_image_size = 1280
e.sift.max_num_features = 3200
for (w, h), names in groups.items():
    reader = pc.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    reader.camera_params = f"{0.69 * w},{w / 2},{h / 2},0"
    pc.extract_features(
        db, photos, names, pc.CameraMode.SINGLE, reader, e, pc.Device.cpu
    )
m = pc.FeatureMatchingOptions()
m.num_threads = 10
pairs = pc.SequentialPairingOptions()
pairs.overlap = 9
pc.match_sequential(db, matching_options=m, pairing_options=pairs, device=pc.Device.cpu)
out = work / "sparse"
out.mkdir(exist_ok=True)
opt = pc.IncrementalPipelineOptions()
opt.num_threads = 8
opt.random_seed = 7
opt.min_model_size = 8
opt.max_num_models = 65
opt.mapper.init_min_tri_angle = 5
opt.mapper.init_min_num_inliers = 45
opt.mapper.abs_pose_min_num_inliers = 20
opt.ba_global_max_num_iterations = 25
opt.ba_global_max_refinements = 2
opt.structure_less_registration_fallback = False
models = pc.incremental_mapping(db, photos, out, opt)
for k, model in models.items():
    print("MODEL", k, model.num_reg_images(), model.num_points3D(), flush=True)

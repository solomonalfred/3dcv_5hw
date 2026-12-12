"""Independent sequential SfM around the bathroom entrance and exterior corner."""

from pathlib import Path
import pycolmap as pc


def solve(photos, work):
    work.mkdir(parents=True, exist_ok=True)
    for name, start, end in [("bathroom", 921, 969), ("exterior", 60, 165)]:
        dest = work / name
        dest.mkdir(exist_ok=True)
        db = dest / "survey.db"
        files = [
            p.name
            for p in sorted(photos.glob("*.jpg"))
            if start <= int(p.stem.split("_")[1]) <= end
        ]
        extraction = pc.FeatureExtractionOptions()
        extraction.num_threads = 6
        extraction.max_image_size = 1280
        extraction.sift.max_num_features = 3600
        reader = pc.ImageReaderOptions()
        reader.camera_model = "SIMPLE_RADIAL"
        pc.extract_features(
            db, photos, files, pc.CameraMode.SINGLE, reader, extraction, pc.Device.cpu
        )
        matching = pc.FeatureMatchingOptions()
        matching.num_threads = 6
        pairing = pc.SequentialPairingOptions()
        pairing.overlap = 8
        pc.match_sequential(db, matching, pairing, device=pc.Device.cpu)
        opts = pc.IncrementalPipelineOptions()
        opts.num_threads = 6
        opts.min_model_size = 4
        opts.mapper.init_min_tri_angle = 5
        opts.mapper.init_min_num_inliers = 45
        opts.mapper.abs_pose_min_num_inliers = 20
        opts.random_seed = 7
        out = dest / "sparse"
        out.mkdir(exist_ok=True)
        models = pc.incremental_mapping(db, photos, out, opts)
        print(
            name,
            [(k, m.num_reg_images(), m.num_points3D()) for k, m in models.items()],
            flush=True,
        )

        if name == "bathroom":
            with pc.Database.open(db) as database:
                for cam in database.read_all_cameras():
                    cam.params = [1320, 960, 720, 0]
                    cam.has_prior_focal_length = True
                    database.update_camera(cam)
            pc.match_exhaustive(db, matching_options=matching, device=pc.Device.cpu)
            opts.mapper.init_min_tri_angle = 3
            opts.mapper.init_min_num_inliers = 30
            opts.mapper.abs_pose_min_num_inliers = 15
            opts.ba_refine_focal_length = False
            opts.random_seed = 9
            extra = dest / "exhaustive"
            extra.mkdir(exist_ok=True)
            pc.incremental_mapping(db, photos, extra, opts)


if __name__ == "__main__":
    import sys

    solve(Path(sys.argv[1]), Path(sys.argv[2]))

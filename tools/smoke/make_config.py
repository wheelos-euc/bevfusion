import argparse
from pathlib import Path

import yaml
from torchpack.utils.config import configs

parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
parser.add_argument("--train-info",
                    type=Path,
                    default=Path("runs/smoke/nuscenes_infos_train.pkl"))
parser.add_argument("--val-info",
                    type=Path,
                    default=Path("runs/smoke/nuscenes_infos_val.pkl"))
parser.add_argument("--output",
                    type=Path,
                    default=Path("runs/smoke/config.yaml"))
parser.add_argument("--sweeps", type=int, default=0)
args = parser.parse_args()
dataset_root = args.dataset_root.resolve()

configs.load(
    "configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml",
    recursive=True,
)
cfg = configs
cfg.dataset_root = f"{dataset_root}/"
cfg.image_size = [128, 352]
cfg.voxel_size = [0.15, 0.15, 0.2]
cfg.max_epochs = 1
cfg.fp16.loss_scale.init_scale = 128
cfg.data.samples_per_gpu = 1
cfg.data.workers_per_gpu = 2
cfg.data.train = cfg.data.train.dataset
cfg.data.train.ann_file = str(args.train_info.resolve())
cfg.data.val.ann_file = str(args.val_info.resolve())
cfg.data.test.ann_file = str(args.val_info.resolve())
cfg.train_pipeline = [
    step for step in cfg.train_pipeline
    if step["type"] not in ("ObjectPaste", "LoadRadarPointsMultiSweeps")
]
cfg.test_pipeline = [
    step for step in cfg.test_pipeline
    if step["type"] != "LoadRadarPointsMultiSweeps"
]
for pipeline in (cfg.train_pipeline, cfg.test_pipeline):
    for step in pipeline:
        if step["type"] == "LoadPointsFromMultiSweeps":
            step["sweeps_num"] = args.sweeps
            step["test_mode"] = pipeline is cfg.test_pipeline
        if step["type"] == "Collect3D":
            step["keys"] = [key for key in step["keys"] if key != "radar"]
cfg.model.encoders.camera.backbone.init_cfg = None
cfg.model.encoders.camera.backbone.with_cp = True
cfg.model.encoders.camera.vtransform.xbound = [-54.0, 54.0, 0.6]
cfg.model.encoders.camera.vtransform.ybound = [-54.0, 54.0, 0.6]
cfg.model.encoders.lidar.backbone.sparse_shape = [720, 720, 41]
cfg.model.encoders.lidar.voxelize.max_voxels = [40000, 40000]
cfg.model.heads.object.train_cfg.grid_size = [720, 720, 41]
cfg.model.heads.object.test_cfg.grid_size = [720, 720, 41]
cfg.evaluation.interval = 2
cfg.log_config.interval = 1

args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("w") as f:
    yaml.safe_dump(cfg.dict(), f, sort_keys=False)

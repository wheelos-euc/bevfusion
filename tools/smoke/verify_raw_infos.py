import argparse
import hashlib
import json
import pickle
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mmcv.parallel import DataContainer
from nuscenes import NuScenes
from nuscenes.utils import splits
from nuscenes.utils.data_classes import Box
from PIL import Image
from pyquaternion import Quaternion

from mmdet3d.datasets import NuScenesDataset
from mmdet3d.datasets.nuscenes_dataset import (
    lidar_nusc_box_to_global,
    output_to_nusc_box,
)
from mmdet3d.datasets.pipelines import LoadPointsFromFile, LoadPointsFromMultiSweeps
from mmdet3d.datasets.pipelines.transforms_3d import GTDepth
from mmdet3d.models.vtransforms.base import BaseDepthTransform
from tools.data_converter.nuscenes_converter import _fill_trainval_infos


def transform(translation, rotation):
    matrix = np.eye(4)
    matrix[:3, :3] = Quaternion(rotation).rotation_matrix
    matrix[:3, 3] = translation
    return matrix


def sensor_to_global(nusc, token):
    record = nusc.get("sample_data", token)
    sensor = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
    ego = nusc.get("ego_pose", record["ego_pose_token"])
    return transform(ego["translation"], ego["rotation"]) @ transform(
        sensor["translation"], sensor["rotation"])


def select_samples(nusc):
    chosen = {}
    scene_sets = {}
    for split, names, count in (("train", splits.train, 4), ("val", splits.val,
                                                             2)):
        scenes = sorted((s for s in nusc.scene if s["name"] in names),
                        key=lambda s: s["name"])
        scene_sets[split] = {s["token"] for s in scenes}
        samples = []
        for index in np.linspace(0, len(scenes) - 1, count, dtype=int):
            token = scenes[index]["first_sample_token"]
            frames = []
            while token:
                frame = nusc.get("sample", token)
                frames.append(frame)
                token = frame["next"]
            samples.extend([frames[0], frames[min(12, len(frames) - 1)]])
        chosen[split] = samples
    empty = next(s for s in nusc.sample
                 if s["scene_token"] in scene_sets["val"] and not s["anns"])
    if empty["token"] not in {s["token"] for s in chosen["val"]}:
        chosen["val"].append(empty)
    return chosen, scene_sets


def check_point_preservation():

    class Probe(BaseDepthTransform):

        def get_cam_feats(self, img, depth, mats_dict):
            return depth

        def bev_pool(self, geom, features):
            return features

    model = Probe(
        1,
        1,
        (4, 4),
        (1, 1),
        (-2, 2, 1),
        (-2, 2, 1),
        (-2, 2, 4),
        (1, 3, 1),
        height_expand=False,
        add_depth_features=False,
    )
    points = torch.tensor([[2.0, 2.0, 3.0, 1.0, 0.0]])
    original = points.clone()
    camera = torch.eye(4).reshape(1, 1, 4, 4)
    lidar = torch.eye(4).reshape(1, 4, 4)
    lidar[0, :3, 3] = torch.tensor([0.3, 0.2, 0.1])
    model(
        torch.zeros(1, 1, 1, 4, 4),
        [points],
        None,
        camera,
        lidar,
        camera,
        camera,
        camera,
        camera,
        camera,
        lidar,
        [{}],
    )
    torch.testing.assert_close(points, original, rtol=0, atol=0)
    data = {
        key: DataContainer(camera[0].clone())
        for key in ("camera2ego", "camera_intrinsics", "img_aug_matrix",
                    "camera2lidar", "lidar2image")
    }
    data.update(
        lidar2ego=DataContainer(lidar[0].clone()),
        lidar_aug_matrix=DataContainer(lidar[0].clone()),
        points=DataContainer(points),
        img=DataContainer(torch.zeros(1, 3, 4, 4)),
    )
    GTDepth(keyframe_only=False)(data)
    torch.testing.assert_close(points, original, rtol=0, atol=0)


def validate(nusc, index_path):
    dataset = NuScenesDataset(
        str(index_path),
        dataset_root=nusc.dataroot,
        pipeline=[],
        modality=dict(use_camera=True, use_lidar=True),
        use_valid_flag=True,
        test_mode=True,
    )
    counts = dict(frames=len(dataset),
                  scenes=0,
                  boxes=0,
                  empty_frames=0,
                  sweeps=0,
                  decoded_images=0,
                  lidar_files=0,
                  unknown_velocities=0,
                  ignored_boxes=0)
    maxima = {}
    scenes = set()
    checked_points = set()

    def close(name, actual, expected, atol=1e-4):
        actual, expected = np.asarray(actual), np.asarray(expected)
        error = float(np.max(np.abs(actual -
                                    expected))) if actual.size else 0.0
        maxima[name] = max(maxima.get(name, 0.0), error)
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)

    load = LoadPointsFromFile(coord_type="LIDAR", load_dim=5, use_dim=5)
    multi = LoadPointsFromMultiSweeps(
        sweeps_num=10,
        load_dim=5,
        use_dim=5,
        test_mode=True,
        pad_empty_sweeps=False,
        remove_close=False,
    )
    for index, info in enumerate(dataset.data_infos):
        sample = nusc.get("sample", info["token"])
        scenes.add(sample["scene_token"])
        lidar_token = sample["data"]["LIDAR_TOP"]
        current = sensor_to_global(nusc, lidar_token)
        _, boxes, _ = nusc.get_sample_data(lidar_token)
        annotations = [
            nusc.get("sample_annotation", t) for t in sample["anns"]
        ]
        counts["boxes"] += len(boxes)
        counts["empty_frames"] += not boxes
        assert info["gt_boxes"].shape == (len(boxes), 7)
        assert info["gt_velocity"].shape == (len(boxes), 2)
        counts["unknown_velocities"] += int(
            np.isnan(info["gt_velocity"]).any(1).sum())
        close("timestamp_us", info["timestamp"], sample["timestamp"], atol=0)
        close("num_lidar_pts",
              info["num_lidar_pts"], [a["num_lidar_pts"] for a in annotations],
              atol=0)
        close("num_radar_pts",
              info["num_radar_pts"], [a["num_radar_pts"] for a in annotations],
              atol=0)
        np.testing.assert_array_equal(
            info["valid_flag"],
            [a["num_lidar_pts"] + a["num_radar_pts"] > 0 for a in annotations],
        )
        stored_centers = info["gt_boxes"][:, :3].copy()
        stored_centers[:, 2] += info["gt_boxes"][:, 5] / 2
        close("stored_center_m", stored_centers,
              np.array([b.center for b in boxes]).reshape(-1, 3))
        names = [dataset.NameMapping.get(b.name, b.name) for b in boxes]
        assert info["gt_names"].tolist() == names
        counts["ignored_boxes"] += sum(name not in dataset.CLASSES
                                       for name in names)
        if info["prev"] >= 0:
            assert dataset.data_infos[info["prev"]]["token"] == sample["prev"]
        data = dataset.get_data_info(index)
        ann = data["ann_info"]
        mask = info["valid_flag"]
        assert ann["gt_labels_3d"].dtype == np.int64
        assert ann["gt_bboxes_3d"].tensor.isfinite().all()
        np.testing.assert_array_equal(ann["gt_labels_3d"], [
            dataset.CLASSES.index(name) if name in dataset.CLASSES else -1
            for name, keep in zip(names, mask) if keep
        ])
        expected = [b for b, keep in zip(boxes, mask) if keep]
        close("gravity_center_m", ann["gt_bboxes_3d"].gravity_center.numpy(),
              np.array([b.center for b in expected]).reshape(-1, 3))
        close("dimensions_m", ann["gt_bboxes_3d"].dims.numpy(),
              np.array([b.wlh for b in expected]).reshape(-1, 3))
        if expected:
            legacy = ann["gt_bboxes_3d"]
            for corners, b in zip(legacy.corners.numpy(), expected):
                projected = Box(
                    b.center, b.wlh,
                    Quaternion(axis=[0, 0, 1],
                               radians=b.orientation.yaw_pitch_roll[0]))
                distances = np.linalg.norm(corners[:, None, :] -
                                           projected.corners().T[None, :, :],
                                           axis=2)
                close("yaw_only_corners_m", distances.min(1), np.zeros(8))
            converted = output_to_nusc_box(
                dict(
                    boxes_3d=legacy,
                    scores_3d=torch.ones(len(expected)),
                    labels_3d=torch.zeros(len(expected), dtype=torch.long),
                ))
            for b, original in zip(converted, expected):
                delta = b.orientation.yaw_pitch_roll[
                    0] - original.orientation.yaw_pitch_roll[0]
                close("yaw_rad", np.arctan2(np.sin(delta), np.cos(delta)), 0,
                      1e-5)
            global_boxes = lidar_nusc_box_to_global(
                info,
                converted,
                dataset.CLASSES,
                SimpleNamespace(class_range={c: 1e9
                                             for c in dataset.CLASSES}),
            )
            for b, a in zip(global_boxes,
                            (a for a, keep in zip(annotations, mask) if keep)):
                close("global_center_m", b.center, a["translation"])
                close("global_dimensions_m", b.wlh, a["size"])
                velocity = nusc.box_velocity(a["token"])[:2]
                if np.isfinite(velocity).all():
                    local = current[:3, :3].T @ np.r_[velocity, 0.0]
                    projected = current[:3, :3] @ np.r_[local[:2], 0.0]
                    close("global_planar_velocity_mps", b.velocity[:2],
                          projected[:2])
                    error = float(np.max(np.abs(b.velocity[:2] - velocity)))
                    maxima["planar_velocity_projection_difference_mps"] = max(
                        maxima.get("planar_velocity_projection_difference_mps",
                                   0), error)
        for cam_index, (name, cam) in enumerate(info["cams"].items()):
            token = sample["data"][name]
            actual = transform(cam["sensor2lidar_translation"], [1, 0, 0, 0])
            actual[:3, :3] = cam["sensor2lidar_rotation"]
            expected_matrix = np.linalg.inv(current) @ sensor_to_global(
                nusc, token)
            close("camera2lidar", actual, expected_matrix, 1e-7)
            close("lidar2camera", data["lidar2camera"][cam_index],
                  np.linalg.inv(expected_matrix), 1e-5)
            intrinsic = np.eye(4)
            intrinsic[:3, :3] = cam["cam_intrinsic"]
            sensor = nusc.get(
                "calibrated_sensor",
                nusc.get("sample_data", token)["calibrated_sensor_token"])
            close("camera_intrinsic", intrinsic[:3, :3],
                  sensor["camera_intrinsic"], 0)
            close("lidar2image", data["lidar2image"][cam_index],
                  intrinsic @ np.linalg.inv(expected_matrix), 0.002)
            with Image.open(cam["data_path"]) as image:
                image.load()
                assert image.size == (1600, 900)
            counts["decoded_images"] += 1
        for sweep in info["sweeps"]:
            token = sweep["sample_data_token"]
            matrix = np.eye(4)
            matrix[:3, :3] = sweep["sensor2lidar_rotation"]
            matrix[:3, 3] = sweep["sensor2lidar_translation"]
            close("sweep2lidar", matrix,
                  np.linalg.inv(current) @ sensor_to_global(nusc, token), 1e-7)
            close("sweep_timestamp_us", sweep["timestamp"],
                  nusc.get("sample_data", token)["timestamp"], 0)
            assert Path(sweep["data_path"]).is_file()
            counts["sweeps"] += 1
        for path in [info["lidar_path"]
                     ] + [s["data_path"] for s in info["sweeps"]]:
            if path not in checked_points:
                raw = np.fromfile(path, dtype=np.float32)
                assert raw.size and raw.size % 5 == 0
                assert np.isfinite(raw.reshape(-1, 5)).all()
                checked_points.add(path)
        before = load(dict(lidar_path=info["lidar_path"]))
        current_points = before["points"].tensor.clone()
        loaded = multi(
            dict(points=before["points"],
                 timestamp=info["timestamp"],
                 sweeps=info["sweeps"]))["points"].tensor
        close("keyframe_xyz_m", loaded[:len(current_points), :3].numpy(),
              current_points[:, :3].numpy(), 0)
        offset = len(current_points)
        for sweep in info["sweeps"]:
            raw = np.fromfile(sweep["data_path"],
                              dtype=np.float32).reshape(-1, 5)
            segment = loaded[offset:offset + len(raw)].numpy()
            close(
                "sweep_loaded_xyz_m", segment[:, :3],
                raw[:, :3] @ sweep["sensor2lidar_rotation"].T +
                sweep["sensor2lidar_translation"], 1e-4)
            close(
                "time_lag_seconds", segment[:, 4],
                np.full(len(raw),
                        (info["timestamp"] - sweep["timestamp"]) / 1e6), 1e-6)
            offset += len(raw)
        assert offset == len(loaded)
    counts["scenes"] = len(scenes)
    counts["lidar_files"] = len(checked_points)
    return dict(counts=counts, max_errors=maxima)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--report-dir",
                        type=Path,
                        default=Path("runs/index-validation"))
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    output = args.output_dir.resolve()
    report_dir = args.report_dir.resolve()
    if output.is_relative_to(root) or report_dir.is_relative_to(root):
        raise ValueError("Outputs must not be written to the raw dataset")
    targets = {
        s: output / f"nuscenes_infos_{s}_quick.pkl"
        for s in ("train", "val")
    }
    for path in targets.values():
        if path.exists():
            raise FileExistsError(path)
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    check_point_preservation()
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(root), verbose=True)
    selected, scene_sets = select_samples(nusc)
    train, val = _fill_trainval_infos(
        nusc,
        scene_sets["train"],
        scene_sets["val"],
        max_sweeps=10,
        max_radar_sweeps=0,
        samples=selected["train"] + selected["val"],
    )
    report = dict(
        scope="quick_subset_only",
        raw_root=str(root),
        source="raw v1.0-trainval JSON; no existing PKL input",
        point_preservation_fp32="passed",
        splits={},
    )
    with tempfile.TemporaryDirectory(prefix="quick-infos-",
                                     dir=output) as temp:
        for split, infos in (("train", train), ("val", val)):
            for info in infos:
                info.pop("radars")
            path = Path(temp) / targets[split].name
            metadata = dict(
                version="v1.0-trainval",
                box_origin="bottom_center",
                box_convention="wlh_legacy_yaw",
                subset=True,
                max_sweeps=10,
            )
            with path.open("wb") as stream:
                pickle.dump(dict(metadata=metadata, infos=infos), stream)
            report["splits"][split] = validate(nusc, path)
            report["splits"][split]["sha256"] = hashlib.sha256(
                path.read_bytes()).hexdigest()
        assert {x["token"] for x in train}.isdisjoint(x["token"] for x in val)
        for split, target in targets.items():
            (Path(temp) / target.name).replace(target)
    report["elapsed_seconds"] = time.monotonic() - start
    (report_dir /
     "geometry.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

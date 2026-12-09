import argparse
import ast
import os
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
ROOT = parser.parse_args().dataset_root.resolve()
OUT = Path("runs/smoke")
OUT.mkdir(parents=True, exist_ok=True)

selected = {}
for split, count in (("train", 8), ("val", 2)):
    start = time.monotonic()
    with (ROOT / f"nuscenes_infos_{split}.pkl").open("rb") as f:
        source = pickle.load(f)
    if "data_list" not in source:
        raise ValueError(f"Unexpected {split} index format")
    selected[split] = [item["token"] for item in source["data_list"][:count]]
    print(f"Loaded {split} index in {time.monotonic() - start:.1f}s", flush=True)
    del source

tree = ast.parse(Path("mmdet3d/datasets/nuscenes_dataset.py").read_text())
dataset_class = next(node for node in tree.body if isinstance(node, ast.ClassDef))
mapping = next(
    node for node in dataset_class.body
    if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "NameMapping"
        for target in node.targets
    )
)
name_mapping = ast.literal_eval(mapping.value)

converter = ast.parse(Path("tools/data_converter/nuscenes_converter.py").read_text())
functions = [node for node in converter.body if isinstance(node, ast.FunctionDef)
             and node.name in ("_fill_trainval_infos", "obtain_sensor2top")]
module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
mmcv = SimpleNamespace(
    track_iter_progress=lambda items: items,
    check_file_exist=lambda path: Path(path).is_file() or
    (_ for _ in ()).throw(FileNotFoundError(path)),
)
namespace = {
    "mmcv": mmcv,
    "np": np,
    "os": os,
    "Quaternion": Quaternion,
    "NuScenesDataset": SimpleNamespace(NameMapping=name_mapping),
}
exec(compile(module, "nuscenes_converter.py", "exec"), namespace)

start = time.monotonic()
nusc = NuScenes(version="v1.0-trainval", dataroot=str(ROOT), verbose=True)
samples = {sample["token"]: sample for sample in nusc.sample}
for split, tokens in selected.items():
    subset = [dict(samples[token], prev="") for token in tokens]
    mmcv.track_iter_progress = lambda items: subset
    scenes = {sample["scene_token"] for sample in subset}
    infos, _ = namespace["_fill_trainval_infos"](
        nusc, scenes, set(), max_sweeps=0, max_radar_sweeps=0
    )
    for info in infos:
        info.pop("radars")
    with (OUT / f"nuscenes_infos_{split}.pkl").open("wb") as f:
        pickle.dump({"infos": infos, "metadata": {"version": "v1.0-trainval"}}, f)
    print(f"Prepared {len(infos)} {split} samples", flush=True)
print(f"Preparation time: {time.monotonic() - start:.1f}s", flush=True)

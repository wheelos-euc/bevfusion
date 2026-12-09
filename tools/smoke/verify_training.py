import argparse
import functools
import json
import runpy
import sys
import time
from pathlib import Path

import torch
from mmcv.parallel import MMDistributedDataParallel

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--report", required=True, type=Path)
args, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0]] + remaining
report = dict(optimizer_steps=0, finite_losses=[], parameter_updates=[])
original_step = torch.optim.AdamW.step
original_train_step = MMDistributedDataParallel.train_step


@functools.wraps(original_step)
def checked_step(optimizer, *step_args, **kwargs):
    parameters = [
        p for group in optimizer.param_groups for p in group["params"]
        if p.grad is not None
    ]
    assert parameters, "No gradients"
    assert torch.stack([p.grad.isfinite().all()
                        for p in parameters]).all().item()
    probes = [(p, p.detach().clone()) for p in parameters[:16]]
    result = original_step(optimizer, *step_args, **kwargs)
    changed = any(not torch.equal(p, before) for p, before in probes)
    assert changed, "No parameter update in optimizer probes"
    report["optimizer_steps"] += 1
    report["parameter_updates"].append(changed)
    return result


def checked_train_step(model, *inputs, **kwargs):
    result = original_train_step(model, *inputs, **kwargs)
    loss = float(result["loss"].detach())
    assert torch.isfinite(result["loss"]).item(), "Nonfinite loss"
    report["finite_losses"].append(loss)
    return result


torch.optim.AdamW.step = checked_step
MMDistributedDataParallel.train_step = checked_train_step
torch.cuda.reset_peak_memory_stats()
start = time.monotonic()
runpy.run_path("tools/smoke/run.py", run_name="__main__")
torch.cuda.synchronize()
report["elapsed_seconds"] = time.monotonic() - start
report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
assert report["optimizer_steps"] == len(report["finite_losses"]) > 0
args.report.parent.mkdir(parents=True, exist_ok=True)
args.report.write_text(json.dumps(report, indent=2) + "\n")
print("Verified training:", json.dumps(report))
if torch.distributed.is_initialized():
    torch.distributed.destroy_process_group()

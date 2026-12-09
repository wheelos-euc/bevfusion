import os
import runpy

import mmcv.parallel._functions
from mmcv.parallel import MMDistributedDataParallel
import torch


get_stream = mmcv.parallel._functions._get_stream


def get_cuda_stream(device):
    if isinstance(device, int):
        device = torch.device("cuda", device)
    return get_stream(device)


mmcv.parallel._functions._get_stream = get_cuda_stream


def ddp_forward(model, *inputs, **kwargs):
    if model.device_ids:
        inputs, kwargs = model.to_kwargs(inputs, kwargs, model.device_ids[0])
        return model.module(*inputs[0], **kwargs[0])
    return model.module(*inputs, **kwargs)


MMDistributedDataParallel._run_ddp_forward = ddp_forward
runpy.run_path(os.environ.get("BEVFUSION_ENTRY", "tools/train.py"), run_name="__main__")

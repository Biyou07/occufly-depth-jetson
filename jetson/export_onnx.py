#!/usr/bin/env python3
"""Export OccuFly-DepthAnythingV2 to static ONNX at three input resolutions (scene_08 / Phantom 4 RTK aspect ratio).

Uses the metric head (metric_depth/depth_anything_v2/dpt.py) with max_depth=80, the values the checkpoint was trained with.
Usage: python export_onnx.py --weights OccuFly-DepthAnything2.pth --dav2 /path/to/Depth-Anything-V2
"""
import argparse, sys
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--dav2", required=True, help="clone of github.com/DepthAnything/Depth-Anything-V2")
p.add_argument("--out", default=str(Path(__file__).resolve().parent / "onnx"))
args = p.parse_args()

sys.path.insert(0, str(Path(args.dav2) / "metric_depth"))
from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402
from depth_anything_v2.util.transform import Resize  # noqa: E402

model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=80.0)
model.load_state_dict(torch.load(args.weights, map_location="cpu"))
model.eval()
Path(args.out).mkdir(parents=True, exist_ok=True)
for size in (518, 392, 266):
    # same resize rule as the official preprocessing, applied to a 5472x3648 Phantom 4 RTK frame
    w, h = Resize(width=size, height=size, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14,
                  resize_method="lower_bound").get_size(5472, 3648)
    out = Path(args.out) / f"occufly_dav2s_{h}x{w}.onnx"
    torch.onnx.export(model, torch.randn(1, 3, h, w), str(out), opset_version=17, do_constant_folding=True,
                      input_names=["image"], output_names=["depth"], dynamo=False)
    print(f"{size}: {h}x{w} -> {out}")

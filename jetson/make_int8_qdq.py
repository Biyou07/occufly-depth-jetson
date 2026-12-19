#!/usr/bin/env python3
"""Post-training INT8 quantization (explicit Q/DQ) of the static ONNX models with NVIDIA ModelOpt.

Calibration uses 64 VALIDATION frames (scene_06/07, same Phantom 4 RTK camera as scene_08); no test data.
Frames are streamed from the OccuFly Hugging Face zips and preprocessed exactly like the official pipeline.
Writes onnx/occufly_dav2s_<HxW>_int8qdq.onnx next to each FP32 model.
"""
import os, sys
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_url
from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parent
# clone of github.com/DepthAnything/Depth-Anything-V2 (set DAV2=/path/to/it)
sys.path.insert(0, str(Path(os.environ.get("DAV2", ROOT.parent / "Depth-Anything-V2")) / "metric_depth"))
from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize  # noqa: E402
from torchvision.transforms import Compose  # noqa: E402

N_CALIB = 64
SIZES = {518: "518x784", 392: "392x588", 266: "266x392"}


def val_frames():
    out = []
    for scene in ("scene_06", "scene_07"):
        with RemoteZip(hf_hub_url("markus-42/OccuFly", f"OccuFly_Dataset/{scene}.zip", repo_type="dataset")) as z:
            out += [(scene, n) for n in sorted(z.namelist()) if "/images/visual/" in n and n.endswith(".png")]
    return out[:: max(1, len(out) // N_CALIB)][:N_CALIB]


def main():
    cache = ROOT / "calib_cache.npz"
    if cache.exists():
        calib = dict(np.load(cache))
    else:
        tf = {s: Compose([Resize(width=s, height=s, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14,
                                 resize_method="lower_bound", image_interpolation_method=cv2.INTER_CUBIC),
                          NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), PrepareForNet()])
              for s in SIZES}
        calib = {s: [] for s in SIZES}
        frames = val_frames()
        zips = {}
        for i, (scene, name) in enumerate(frames):
            if scene not in zips:
                zips[scene] = RemoteZip(hf_hub_url("markus-42/OccuFly", f"OccuFly_Dataset/{scene}.zip", repo_type="dataset"))
            img = cv2.imdecode(np.frombuffer(zips[scene].read(name), np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
            for s in SIZES:
                calib[s].append(tf[s]({"image": rgb})["image"].astype(np.float32))
            print(f"calib frame {i + 1}/{len(frames)}: {name}", flush=True)
        calib = {f"x{s}": np.stack(v) for s, v in calib.items()}
        np.savez(cache, **calib)

    from modelopt.onnx.quantization import quantize
    for s, shape in SIZES.items():
        src = ROOT / f"onnx/occufly_dav2s_{shape}.onnx"
        dst = ROOT / f"onnx/occufly_dav2s_{shape}_int8qdq.onnx"
        quantize(onnx_path=str(src), quantize_mode="int8", calibration_data={"image": calib[f"x{s}"]},
                 calibration_method="entropy", output_path=str(dst))
        print(f"wrote {dst.name}", flush=True)


if __name__ == "__main__":
    main()

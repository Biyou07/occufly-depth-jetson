#!/usr/bin/env python3
"""Depth accuracy of each TensorRT engine on the Jetson, on the exact preprocessed test tensors from Colab.

Mirrors the official Depth-Anything-V2 protocol: bilinear (align_corners=True) upsampling to the GT grid,
valid GT in [0.001, 80] m, util/metric.py::eval_depth, averaged over frames. Writes results/accuracy_trt.json.
"""
import json
from pathlib import Path

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart

ROOT = Path(__file__).resolve().parent
MIN_D, MAX_D = 0.001, 80.0


def ck(ret):
    err = ret[0] if isinstance(ret, tuple) else ret
    assert err == cudart.cudaError_t.cudaSuccess, err
    return ret[1] if isinstance(ret, tuple) and len(ret) > 1 else None


def upsample_align_corners(d, H, W):
    """Bilinear resize with align_corners=True semantics (same as torch F.interpolate)."""
    h, w = d.shape
    ys, xs = np.linspace(0, h - 1, H), np.linspace(0, w - 1, W)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = d[y0][:, x0] * (1 - wx) + d[y0][:, x1] * wx
    bot = d[y1][:, x0] * (1 - wx) + d[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def eval_depth(p, g):
    t = np.maximum(g / p, p / g)
    dl = np.log(p) - np.log(g)
    return {"d1": float((t < 1.25).mean()), "d2": float((t < 1.25**2).mean()), "d3": float((t < 1.25**3).mean()),
            "abs_rel": float(np.mean(np.abs(p - g) / g)), "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
            "mae": float(np.mean(np.abs(p - g))), "silog": float(np.sqrt(np.mean(dl**2) - 0.5 * np.mean(dl) ** 2))}


class Engine:
    def __init__(self, path):
        logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(Path(path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.in_shape = tuple(self.engine.get_tensor_shape("image"))
        self.out_shape = tuple(self.engine.get_tensor_shape("depth"))
        self.d_in = ck(cudart.cudaMalloc(int(np.prod(self.in_shape)) * 4))
        self.d_out = ck(cudart.cudaMalloc(int(np.prod(self.out_shape)) * 4))
        self.ctx.set_tensor_address("image", self.d_in)
        self.ctx.set_tensor_address("depth", self.d_out)
        self.stream = ck(cudart.cudaStreamCreate())
        self.h_out = np.empty(self.out_shape, np.float32)

    def __call__(self, x):
        x = np.ascontiguousarray(x, np.float32)
        ck(cudart.cudaMemcpyAsync(self.d_in, x.ctypes.data, x.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        assert self.ctx.execute_async_v3(self.stream)
        ck(cudart.cudaMemcpyAsync(self.h_out.ctypes.data, self.d_out, self.h_out.nbytes,
                                  cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        ck(cudart.cudaStreamSynchronize(self.stream))
        return self.h_out.reshape(self.out_shape[-2:]).copy()


def main():
    frames = sorted((ROOT / "jetset/test").glob("*.npz"))
    print(f"{len(frames)} test frames", flush=True)
    results = {}
    for eng_path in sorted((ROOT / "engines").glob("*.engine")):
        tag = eng_path.stem                      # e.g. 518x784_fp16
        h = int(tag.split("x")[0])
        eng = Engine(eng_path)
        rows = []
        for f in frames:
            z = np.load(f)
            gt = z["gt"].astype(np.float32)
            pred = upsample_align_corners(eng(z[f"x{h}"][None].astype(np.float32)), *gt.shape)
            v = (gt >= MIN_D) & (gt <= MAX_D)
            if v.sum() < 10:
                continue
            rows.append({"frame": f.stem, **eval_depth(np.maximum(pred[v], 1e-3), gt[v])})
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "frame"}
        results[tag] = {"n": len(rows), "mean": mean, "frames": rows}
        print(f"{tag}: n={len(rows)} " + " ".join(f"{k}={v:.4f}" for k, v in mean.items()), flush=True)
    json.dump(results, open(ROOT / "results/accuracy_trt.json", "w"), indent=2)


if __name__ == "__main__":
    main()

# OccuFly-DepthAnythingV2 on a Jetson Orin NX

Reproduction and embedded deployment benchmark of [`markus-42/OccuFly-DepthAnythingV2`](https://huggingface.co/markus-42/OccuFly-DepthAnythingV2),
the aerial metric-depth model released with [OccuFly](https://github.com/markus-42/OccuFly) (Gross et al., CVPR 2026 Oral).

The goal is simple: first verify that the released checkpoint reproduces the paper's published accuracy on the full test split,
then measure how fast, accurate, and power-hungry it actually is when deployed with TensorRT on drone-class edge hardware.
This README is self-contained—every result, verification check, and caveat is reported below directly from the saved raw outputs and logs.

1. **Reproduction**: on the full test split (3,842 frames), six of seven metrics match Table 5 to the third decimal and Table 12 (per altitude) within `0.001` (`~0.003 m` for `RMSE`/`MAE`).
2. **Deployment**: on a Jetson Orin NX 16 GB, TensorRT **FP16** runs at full resolution (`518×784`) in **25.4 ms (39.3 FPS)** at **30.6 W**—**4.85× faster** than FP32 (`123.2 ms`) with **no accuracy loss**.
3. **Checkpoint loading note**: the checkpoint uses the `metric_depth` head (`max_depth=80.0`), not the relative-depth class (snippet in Section 4; walkthrough in [`01_quick_benchmark.ipynb`](01_quick_benchmark.ipynb)).

---

## 1. Reproduction (Full Test Split: `scene_08` + `scene_09`)

Before trusting any embedded benchmark, we first confirm the model and evaluation pipeline match the paper on all **3,842** test frames
using the released checkpoint and the official Depth-Anything-V2 `metric_depth` evaluation code: bilinear upsampling (`align_corners=True`)
to the GT grid, valid GT in `[0.001, 80.0]` m, `eval_depth`, mean over frames.

### Overall (Table 5)

| | δ1 ↑ | δ2 ↑ | δ3 ↑ | AbsRel ↓ | RMSE (m) ↓ | MAE (m) ↓ | SILog ↓ |
|---|---|---|---|---|---|---|---|
| Paper, Table 5 | 0.834 | 0.976 | 0.999 | 0.134 | 4.844 | 4.193 | 0.112 |
| **This repo (n = 3,842)** | **0.8340** | **0.9764** | **0.9988** | **0.1336** | **4.8442** | **4.1933** | **0.1347** |

### Per Altitude (Table 12)

| Altitude | Frames | Source | δ1 ↑ | δ2 ↑ | δ3 ↑ | AbsRel ↓ | RMSE (m) ↓ | MAE (m) ↓ | SILog ↓ |
|---|---|---|---|---|---|---|---|---|---|
| 50 m | 1,487 | Paper | 0.844 | 0.997 | 1.000 | 0.129 | 5.985 | 5.261 | 0.114 |
| 50 m | 1,487 | **This repo** | **0.8441** | **0.9967** | **1.0000** | **0.1290** | **5.9854** | **5.2605** | **0.1348** |
| 40 m | 1,732 | Paper | 0.795 | 0.957 | 0.998 | 0.148 | 4.486 | 3.823 | 0.119 |
| 40 m | 1,732 | **This repo** | **0.7950** | **0.9570** | **0.9980** | **0.1483** | **4.4882** | **3.8261** | **0.1449** |
| 30 m | 623 | Paper | 0.919 | 0.982 | 0.998 | 0.103 | 3.108 | 2.666 | 0.086 |
| 30 m | 623 | **This repo** | **0.9184** | **0.9818** | **0.9980** | **0.1037** | **3.1097** | **2.6666** | **0.1062** |

- **Why SILog differs**: we use Depth-Anything-V2's `sqrt(mean(d²) − 0.5·mean(d)²)` where `d = log(pred) − log(gt)`; the paper presumably uses another `SILog` variant.
- **GT cap check (`80 m` vs `200 m`)**: widening the valid GT upper bound to `200 m` leaves `AbsRel` (`0.1336 → 0.1336`) and `δ1` (`0.8340 → 0.8340`) unchanged, with only tiny shifts in `MAE` (`4.1933 → 4.1963 m`), `RMSE` (`4.8442 → 4.8663 m`), and `SILog` (`0.1347 → 0.1350`). Very few test pixels lie beyond `80 m`, so the cap is not hiding errors or explaining the `SILog` difference.

### Context: Test Scene Difficulty & Input Resolution

The two test scenes come from different drones and are not equally hard—`scene_09` (Mavic 3E, 77% of the test split) accounts for most of the overall error:

| Scene | Camera | Frames (30 / 40 / 50 m) | δ1 ↑ | AbsRel ↓ | RMSE (m) ↓ | MAE (m) ↓ |
|---|---|---|---|---|---|---|
| `scene_08` | Phantom 4 RTK | 882 (383 / 316 / 183) | 0.9504 | 0.0807 | 3.3135 | 2.9014 |
| `scene_09` | Mavic 3E | 2,960 (240 / 1,416 / 1,304) | 0.7993 | 0.1493 | 5.3003 | 4.5782 |

To see whether downscaling the input is a cheap way to speed up inference, we also evaluated two smaller resolutions on the full 3,842-frame test split in PyTorch (cap = 80 m):

| Short-side target | δ1 ↑ | δ2 ↑ | δ3 ↑ | AbsRel ↓ | RMSE (m) ↓ | MAE (m) ↓ | SILog ↓ |
|---|---|---|---|---|---|---|---|
| 518 px (native) | 0.8340 | 0.9764 | 0.9988 | 0.1336 | 4.8442 | 4.1933 | 0.1347 |
| 392 px | 0.7421 | 0.9225 | 0.9832 | 0.1992 | 6.3037 | 5.4751 | 0.1745 |
| 266 px | 0.5912 | 0.8447 | 0.9456 | 0.2976 | 8.9527 | 7.9178 | 0.2308 |

---

## 2. Jetson Orin NX 16 GB Deployment Benchmark

With the PyTorch baseline verified, we exported static ONNX models (`opset=17`, Phantom 4 RTK aspect ratio) and benchmarked FP32, FP16, and INT8 TensorRT engines on a **Jetson Orin NX 16 GB** (Super dev kit, `MAXN_SUPER`, JetPack R39, TensorRT `10.16` / `v101602`, default clocks, `--memPoolSize=workspace:4G`—allowing up to 4 GiB of temporary GPU scratch memory during engine building for tactic selection, not permanent runtime usage).

- **Latency**: `trtexec --warmUp=3000 --duration=30 --useSpinWait --percentile=90,95,99` GPU compute time (**network only**: no image decoding, resizing, or ROS overhead). Note that full `trtexec` host+H2D+compute+D2H latency is only ~0.3 ms higher at `518×784` FP16 (`25.72 ms` median vs `25.42 ms` GPU compute); `trtexec` ran with default flags (TF32 enabled on FP32 builds).
- **Power**: `tegrastats --interval 100` sampling the board input rail (`VDD_IN`) over the middle 20 s of each 30 s sustained run (191 samples/config; idle baseline: **8.30 W**, `Tj max 58.7 °C`, 96 samples; GPU utilization 98–99% during all runs).
- **INT8 quantization**: NVIDIA ModelOpt post-training quantization (explicit Q/DQ graph, `entropy` calibration) calibrated on **64 validation frames** from `scene_06`/`scene_07` (same Phantom 4 RTK camera as `scene_08`, never test frames), built with `trtexec --int8 --fp16` so remaining layers fall back to FP16.
- **On-device accuracy**: measured **on the Jetson** for every engine on the same **147 preprocessed `scene_08` test frames** (every 6th frame of the 882 sorted `scene_08` frames, saved as compressed `float16` `.npz` tensors—620 MB total—to guarantee identical inputs without transferring ~3.7 GB for all 882 frames).

| Input (H×W) | Precision | Median ms | p99 ms | FPS | Board W | Engine MB | Tj max °C | AbsRel ↓ | δ1 ↑ | RMSE (m) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| 518×784 | FP32 | 123.2 | 123.8 | 8.1 | 31.4 | 95.6 | 78.4 | 0.0820 | 0.946 | 3.424 |
| 518×784 | **FP16** | **25.4** | **25.5** | **39.3** | **30.6** | **52.6** | **76.8** | **0.0819** | **0.946** | **3.421** |
| 518×784 | INT8 | 23.3 | 23.4 | 42.8 | 28.9 | 28.6 | 73.1 | 0.0969 | 0.918 | 3.929 |
| 392×588 | FP32 | 53.9 | 54.2 | 18.5 | 29.2 | 96.4 | 76.7 | 0.1634 | 0.798 | 5.825 |
| 392×588 | FP16 | 13.7 | 13.8 | 73.1 | 29.9 | 50.8 | 75.1 | 0.1631 | 0.799 | 5.814 |
| 392×588 | INT8 | 11.5 | 11.6 | 86.7 | 26.9 | 28.4 | 71.9 | 0.1798 | 0.752 | 6.335 |
| 266×392 | FP32 | 19.5 | 19.7 | 51.3 | 28.4 | 96.7 | 71.1 | 0.2674 | 0.511 | 9.129 |
| 266×392 | FP16 | 6.2 | 6.2 | 161.5 | 28.1 | 53.7 | 75.3 | 0.2672 | 0.511 | 9.123 |
| 266×392 | INT8 | 5.3 | 5.3 | 188.8 | 24.7 | 28.3 | 75.5 | 0.2727 | 0.538 | 9.260 |

*The `AbsRel`, `δ1`, and `RMSE` columns above are on the 147-frame `scene_08` subset (easier than the full test set).*

- **FP16 is the sweet spot**: **4.85×** faster than FP32 at `518×784` (3.95× at `392×588`, 3.15× at `266×392`) and lossless.
- **INT8 (post-training) is not worth it without QAT**: at `518×784`, it adds only **+9.0% FPS** (`39.3 → 42.8`) while increasing `AbsRel` by **+18.3%** (`0.0819 → 0.0969`). At `392×588` it adds +18.6% FPS for +10.3% `AbsRel`; at `266×392`, +16.9% FPS for +2.1% `AbsRel`.
- **Lower input resolution is not a free speed knob**: on the full test set, `AbsRel` jumps from `0.134` → `0.199` (392 px) → `0.298` (266 px).

![Speed vs accuracy on Jetson Orin NX](fig_jetson.png)

---

## 3. Verification: TensorRT vs PyTorch Parity

To confirm that ONNX export and TensorRT conversion did not introduce numerical bugs, we compared per-frame `AbsRel` on device ([`jetson/results/accuracy_trt.json`](jetson/results/accuracy_trt.json)) against the exact same 147 frames from the PyTorch run ([`results/test_frames.jsonl`](results/test_frames.jsonl)):

| Engine | PyTorch Mean | TRT Mean | Mean Diff | Median `\|Diff\|` | Max Single-Frame `\|Diff\|` |
|---|---|---|---|---|---|
| `518×784` FP32 | 0.081979 | 0.081982 | `+0.000003` | 0.000061 | 0.000715 |
| `392×588` FP32 | 0.163462 | 0.163441 | `-0.000021` | 0.000073 | 0.000589 |
| `266×392` FP32 | 0.267366 | 0.267361 | `-0.000005` | 0.000086 | 0.000689 |
| `518×784` FP16 | 0.081979 | 0.081864 | `-0.000115` | 0.000309 | 0.001769 |
| `392×588` FP16 | 0.163462 | 0.163061 | `-0.000401` | 0.000382 | 0.003364 |
| `266×392` FP16 | 0.267366 | 0.267161 | `-0.000205` | 0.000479 | 0.004345 |

Per-frame `INT8 − FP32` regression distribution (showing the INT8 drop is systematic, not a single outlier):
- `518×784`: mean `+0.0149`, median `+0.0097`, p90 `+0.0618`, max `+0.1444`; worse on **97 / 147** frames (worse by `>0.01` on 71 frames vs better by `>0.01` on 26).
- `392×588`: mean `+0.0164`, max `+0.1445`; worse on **99 / 147** frames.
- `266×392`: mean `+0.0054`, max `+0.1848`; worse on **73 / 147** frames.

This closes a clean two-step chain: **PyTorch reproduces the paper on all 3,842 test frames**, and **TensorRT FP32/FP16 on the Jetson matches that PyTorch pipeline** on the 147-frame `scene_08` subset.

---

## 4. Checkpoint Loading Note

The released checkpoint uses the `metric_depth` head (`max_depth=80.0`), not the relative-depth `DepthAnythingV2` class. Loading it into the relative-depth class succeeds without error but outputs the wrong depth scale. Use:

```python
from metric_depth.depth_anything_v2.dpt import DepthAnythingV2

model = DepthAnythingV2(
    encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=80.0
)
model.load_state_dict(torch.load("OccuFly-DepthAnything2.pth", map_location="cpu"))
model.eval()
```

---

## 5. Scope & Limitations

- **Network-only latency**: measured inside `trtexec` after warm-up; excludes camera capture, decoding, resizing/normalization, depth post-processing, and ROS middleware overhead.
- **Single fixed aspect ratio on Jetson**: the TensorRT engines use `scene_08`'s Phantom 4 RTK aspect ratio (`5472×3648` → `518×784`, `392×588`, `266×392`). `scene_09` (Mavic 3E) has a different aspect ratio and would need its own static engines.
- **Post-training quantization only**: INT8 results reflect ModelOpt entropy PTQ without quantization-aware training (QAT).
- **No training**: all experiments use the released checkpoint as published.
- **SILog formula**: uses Depth-Anything-V2's built-in definition (`0.135` vs paper's `0.112`).

---

## 6. Reproduce

| Notebook / script | Runs on | What it does |
|---|---|---|
| [`01_quick_benchmark.ipynb`](01_quick_benchmark.ipynb) | Colab T4 (`colab` CLI) | PyTorch → ONNX → TensorRT FP16 on 15 frames, explained step by step |
| [`02_full_test_eval.ipynb`](02_full_test_eval.ipynb) | Colab T4 | Streams full 3,842-frame test split from HF (no 80 GB download); reproduction + resolution; exports Jetson test tensors |
| [`03_results_and_jetson.ipynb`](03_results_and_jetson.ipynb) | any CPU | Builds the tables and figure above from the saved results |
| [`jetson/export_onnx.py`](jetson/export_onnx.py) | any CPU | Static ONNX models (`opset=17`) at the three input resolutions |
| [`jetson/make_int8_qdq.py`](jetson/make_int8_qdq.py) | any CPU | ModelOpt INT8 Q/DQ models, calibrated on 64 validation frames (`scene_06`/`scene_07`) |
| [`jetson/bench_latency_power.py`](jetson/bench_latency_power.py) | Jetson | Builds engines with `trtexec`, measures latency + board power |
| [`jetson/eval_trt_accuracy.py`](jetson/eval_trt_accuracy.py) | Jetson | Depth accuracy of every engine on device |

```bash
colab new -s occufly --gpu T4
colab exec -s occufly --timeout 1800 -f 02_full_test_eval.ipynb
colab stop -s occufly
```

Executed copies with all outputs are the `*_output.ipynb` files.
Per-frame results: [`results/test_frames.jsonl`](results/test_frames.jsonl), [`results/full_eval_summary.json`](results/full_eval_summary.json), [`results/results_summary.json`](results/results_summary.json);
Jetson results and raw `trtexec` / `tegrastats` logs: [`jetson/results/`](jetson/results/), [`jetson/logs/`](jetson/logs/).

The model and dataset are by Markus Gross et al. and licensed CC BY-NC-SA 4.0; this repository contains no weights or data, only code and measurements.

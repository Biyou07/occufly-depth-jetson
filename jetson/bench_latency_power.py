#!/usr/bin/env python3
"""Build TensorRT engines and measure latency + power on a Jetson.

For every ONNX in onnx/ and every precision, builds an engine with trtexec, then runs a sustained
trtexec benchmark while tegrastats samples board power. Idle power is measured first and subtracted.
Writes results/latency_power.json.
"""
import json, re, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
PRECISIONS = {"fp32": [], "fp16": ["--fp16"], "int8": ["--int8", "--fp16"]}  # int8 = ModelOpt QDQ graph, fp16 fallback
DURATION = 30  # seconds of sustained inference per config
(ROOT / "engines").mkdir(exist_ok=True); (ROOT / "results").mkdir(exist_ok=True); (ROOT / "logs").mkdir(exist_ok=True)


def tegrastats(seconds, logfile):
    """Sample tegrastats every 100 ms for `seconds`; return mean rails in mW and max GPU load/temps."""
    p = subprocess.Popen(["tegrastats", "--interval", "100"], stdout=subprocess.PIPE, text=True)
    lines, t0 = [], time.time()
    while time.time() - t0 < seconds:
        lines.append(p.stdout.readline())
    p.terminate()
    Path(logfile).write_text("".join(lines))
    return parse_tegra(lines)


def parse_tegra(lines):
    vin, vgpu, gr3d, tj = [], [], [], []
    for l in lines:
        m = re.search(r"VDD_IN (\d+)mW", l); vin += [int(m.group(1))] if m else []
        m = re.search(r"VDD_CPU_GPU_CV (\d+)mW", l); vgpu += [int(m.group(1))] if m else []
        m = re.search(r"GR3D_FREQ (\d+)%", l); gr3d += [int(m.group(1))] if m else []
        m = re.search(r"tj@([\d.]+)C", l); tj += [float(m.group(1))] if m else []
    return {"vdd_in_mw": statistics.mean(vin), "vdd_cpu_gpu_cv_mw": statistics.mean(vgpu),
            "gr3d_mean_pct": statistics.mean(gr3d), "tj_max_c": max(tj), "samples": len(vin)}


def run(cmd, log):
    r = subprocess.run(cmd, capture_output=True, text=True)
    Path(log).write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"failed: {' '.join(cmd)} (see {log})")
    return r.stdout


def parse_trtexec(out):
    def grab(label):
        m = re.search(label + r": min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms, "
                      r"percentile\(90%\) = ([\d.]+) ms, percentile\(95%\) = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms", out)
        k = ["min", "max", "mean", "median", "p90", "p95", "p99"]
        return dict(zip(k, map(float, m.groups())))
    thr = float(re.search(r"Throughput: ([\d.]+) qps", out).group(1))
    return {"gpu_compute_ms": grab("GPU Compute Time"), "latency_ms": grab("Latency"), "throughput_qps": thr}


def main():
    only = set(sys.argv[1:])  # optional filter, e.g. "518x784"
    print("idle power baseline (10 s)...", flush=True)
    idle = tegrastats(10, ROOT / "logs/tegrastats_idle.log")
    print(idle, flush=True)
    results = {"idle": idle, "configs": []}
    for onnx in sorted((ROOT / "onnx").glob("occufly_dav2s_*.onnx")):
        shape = onnx.stem.split("_")[-1]
        if shape == "int8qdq" or (only and shape not in only):
            continue
        for prec, flags in PRECISIONS.items():
            src = onnx.with_name(onnx.stem + "_int8qdq.onnx") if prec == "int8" else onnx
            if not src.exists():
                print(f"skip {shape} {prec}: {src.name} missing", flush=True)
                continue
            eng = ROOT / f"engines/{shape}_{prec}.engine"
            tag = f"{shape}_{prec}"
            if not eng.exists():
                t0 = time.time()
                run([TRTEXEC, f"--onnx={src}", f"--saveEngine={eng}", "--memPoolSize=workspace:4G",
                     "--skipInference", *flags], ROOT / f"logs/build_{tag}.log")
                print(f"built {tag} in {time.time() - t0:.0f} s", flush=True)
            # sustained run; power sampled in parallel over the middle of it
            cmd = [TRTEXEC, f"--loadEngine={eng}", "--warmUp=3000", f"--duration={DURATION}", "--useSpinWait",
                   "--percentile=90,95,99"]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            time.sleep(8)  # skip engine load + warm-up
            power = tegrastats(DURATION - 10, ROOT / f"logs/tegrastats_{tag}.log")
            out = p.communicate()[0]
            (ROOT / f"logs/bench_{tag}.log").write_text(out)
            r = {"shape": shape, "precision": prec, "engine_mb": eng.stat().st_size / 2**20, **parse_trtexec(out),
                 "power": power}
            r["energy_mj_per_frame_total"] = power["vdd_in_mw"] / r["throughput_qps"]
            r["energy_mj_per_frame_above_idle"] = (power["vdd_in_mw"] - idle["vdd_in_mw"]) / r["throughput_qps"]
            results["configs"].append(r)
            print(f"{tag}: median {r['gpu_compute_ms']['median']:.2f} ms, p99 {r['gpu_compute_ms']['p99']:.2f} ms, "
                  f"{r['throughput_qps']:.1f} FPS, {power['vdd_in_mw']/1000:.1f} W board, "
                  f"{r['energy_mj_per_frame_total']:.0f} mJ/frame, GPU {power['gr3d_mean_pct']:.0f}%, Tj {power['tj_max_c']:.0f} C",
                  flush=True)
            time.sleep(10)  # cool-down between configs
    json.dump(results, open(ROOT / "results/latency_power.json", "w"), indent=2)


if __name__ == "__main__":
    main()

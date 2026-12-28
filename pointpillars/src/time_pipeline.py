import ctypes
import time
import numpy as np
import torch
import dataloading
import pillars as da
import parse_data as parse
from model import PointPillars

N_WARMUP, N_RUNS = 50, 500
device = torch.device("cuda")


def stats(ms):
    ms = np.asarray(ms)
    return f"median {np.median(ms):6.2f} ms | p95 {np.percentile(ms, 95):6.2f} ms | mean {ms.mean():6.2f} ms"


def time_gpu(fn, x):
    for _ in range(N_WARMUP):
        fn(x)
    torch.cuda.synchronize()
    out = []
    for _ in range(N_RUNS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(x); e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e))
    return out


# CPU preprocessing
def preprocess(pts):
    r = np.hypot(pts[:, 0], pts[:, 1])
    ang = np.abs(np.degrees(np.arctan2(pts[:, 1], pts[:, 0])))
    pts = pts[(r < 23) & (ang < 90 + dataloading.MAX_YAW)]
    pts, ids = da.clean_and_assign(pts, da.x_range, da.y_range, da.num_cells_x, da.num_cells_y)
    return da.select_points(pts, ids, da.num_cells_x, da.num_cells_y,
                            da.max_points_per_pillar, da.pillar_size_x, da.pillar_size_y)


frames = parse.real_test if len(parse.real_test) else parse.sim_val
pre_ms = []
for i in range(N_RUNS):
    pts = dataloading.load_points(frames[i % len(frames)][0])
    t = time.perf_counter(); arr = preprocess(pts); pre_ms.append((time.perf_counter() - t) * 1e3)

# CUDA preprocessing
floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
lib = ctypes.CDLL("../cuda/libpillars.so")
lib.run_pillarize.argtypes = [floats, ctypes.c_int, floats, ints]
lib.run_pillarize.restype = None
lib.pillarize_init(200000)

num_pillars = da.num_cells_x * da.num_cells_y
out = np.zeros((da.NUM_CHANNELS, num_pillars, da.max_points_per_pillar), dtype=np.float32)
count = np.zeros(num_pillars, dtype=np.int32)
cuda_ms = []
for i in range(N_WARMUP + N_RUNS):
    pts = dataloading.load_points(frames[i % len(frames)][0])
    t = time.perf_counter(); lib.run_pillarize(pts, len(pts), out, count); ms = (time.perf_counter() - t) * 1e3
    if i >= N_WARMUP:
        cuda_ms.append(ms)
lib.pillarize_free()

# PyTorch inference
model = PointPillars().to(device).eval()
ckpt = torch.load(parse.checkpoint_path, map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
x = torch.from_numpy(arr).float().unsqueeze(0).to(device)

with torch.no_grad():
    fp32_ms = time_gpu(model, x)
    model.half()
    fp16_ms = time_gpu(model, x.half())
    model.float()

n_params = sum(p.numel() for p in model.parameters())
print(f"\nGPU: {torch.cuda.get_device_name(0)} | params: {n_params:,} | batch 1 | {N_RUNS} runs")
print(f"CPU preprocessing      : {stats(pre_ms)}")
print(f"CUDA preprocessing     : {stats(cuda_ms)}")
print(f"PyTorch FP32 inference : {stats(fp32_ms)}")
print(f"PyTorch FP16 inference : {stats(fp16_ms)}")


# ONNX export for TensorRT
def export(path, half):
    try:
        with torch.no_grad():
            if half:
                model.half()
            torch.onnx.export(model, x.half() if half else x, path, opset_version=17, dynamo=False,
                              input_names=["pillars"], output_names=["classification", "location"])
        print(f"Exported {path}")
    except Exception as err:
        print(f"Export of {path} failed: {err}")
    finally:
        model.float()


print()
export("pointpillars.onnx", half=False)
export("pointpillars_fp16.onnx", half=True)
print("Next: python3 trt_bench.py")
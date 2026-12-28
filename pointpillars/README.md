# Cone Detection

A small PointPillars-style network that finds cones in LiDAR scans, plus the CUDA kernel that prepares each scan for it.

## Results

### Accuracy on held-out real LiDAR

| Training data | Precision | Recall | F1 | F1 ignoring color |
|---|---|---|---|---|
| Simulation only (average of 3 runs) | 0.85 | 0.72 | 0.78 | 0.85 |
| Simulation + real (average of 3 runs) | 0.97 | 0.91 | **0.94** | 0.94 |

A detection counts only if it is within 15 cm of the labeled cone and has the right color. Both rows are scored on the same 112 frames and 1,004 cone labels. The same physical cone appears in many frames, so the number of distinct cones is much smaller.

The simulation-only runs scored between 0.76 and 0.80. The simulation + real runs all scored 0.94. Adding real data helps in two ways: the network finds more of the cones, and it stops mixing up colors. With real data, every scored cone it found had the right color, in all three runs.

Running the network in FP16 (PyTorch) changes F1 by about 0.001.

### Speed

RTX 4060 Laptop GPU, batch size 1, 500 runs. Jetson Orin Nano numbers are not measured yet.

| Stage | Median | p95 |
|---|---|---|
| Preprocessing, NumPy on the CPU | 8.22 ms | 10.26 ms |
| **Preprocessing, CUDA** | **0.64 ms** | **0.72 ms** |
| PyTorch FP32 inference | 2.27 ms | 2.57 ms |
| PyTorch FP16 inference | 1.45 ms | 1.76 ms |
| TensorRT FP32 inference | 0.97 ms | 1.02 ms |
| **TensorRT FP16 inference** | **0.39 ms** | **0.62 ms** |

Preprocessing was the slowest step, so I moved it to a CUDA kernel. It is about 13x faster than the NumPy version, and that includes copying the points to the GPU and the result back. With TensorRT FP16, preprocessing and inference add up to about 1 ms.

## How it works

1. **Pillars.** Points in a 20 x 20 m area in front of the car go into an 80 x 80 grid of 25 cm pillars, with up to 24 points each.
2. **Network.** A small PointPillars-style network with 376,486 parameters. It uses depthwise separable convolutions, which take about 85% fewer parameters than the same layout with standard 3x3 convolutions.
3. **Context block.** Dilated convolutions widen the receptive field. Far cones return very few points, so the network needs the cones around them to work out color.
4. **Output.** A heatmap for each cone type, plus an offset from the pillar center. There are no bounding boxes, because the planner only needs cone positions.

## The CUDA kernel

`cuda/pillars.cu` turns a raw scan into the pillar tensor in one kernel, with one thread per point. Each thread checks the range, finds its pillar, claims a slot with `atomicAdd` and writes its six values. There is no sort, because the network max-pools over each pillar and the order of points inside it does not matter.

Each pillar holds up to 24 points, and any extra points are dropped.

I checked it two ways:

- **Same pillars as NumPy.** `compare_numpy.py` runs both versions on 112 real scans. All 170,083 pillars it compared were identical. Another 10 had a different point count, most likely from points right on a cell edge, since the kernel uses 32-bit math and NumPy uses 64-bit.
- **Same accuracy.** About 1 in 8 pillars has more than 24 points. Both versions keep 24 of them, but not the same 24, so those can't be compared directly. `compare_f1.py` scores the trained network on both instead: 0.939 F1 with NumPy and 0.937 with the kernel, about the same as the change between two NumPy runs.

## How I split and scored the data

My first evaluation had three problems, all fixed here:

- **I was picking the checkpoint and threshold on the test set.** Both are now picked on a simulated track the model never trains on.
- **Train and test frames could see the same cones.** The frames were split by position, but LiDAR sees about 22 m ahead. The scorer now ignores any cone within 22.9 m of a position the car was at in a training frame.
- **The two models were scored on different cones.** That filter was off for the simulation-only model, so the scores could not be compared. Both now use the same cones.

![Car positions by split](../docs/split.png)

### A frame it gets wrong

![A held-out frame with mistakes](../docs/failure.png)

Two missed cones (red rings) and one wrong color (magenta). All three are 18 to 20 m away, at the edge of the range, where a cone only gets a few LiDAR points. Every closer cone is right.

## Limitations

- All of the real data is one run on one track, so train and test share the same sensor, weather and surface. Read 0.94 as performance in familiar conditions. The simulation-only score is the better guide to new ones.
- FP16 accuracy was measured in PyTorch, not in the TensorRT engine.
- Nothing here has run on the car yet.

## Running it

The datasets are not included, so training needs your own data in `data/`. `parse_data.py` lists the scenes it expects.

```
pip install torch numpy scipy matplotlib
cd src
python3 parse_data.py             # check the split
python3 train.py                  # train, then score the real test set once
```

To build the CUDA kernel and check it (set `-arch` for your GPU):

```
cd cuda
nvcc -O3 -arch=sm_89 -shared -Xcompiler -fPIC pillars.cu -o libpillars.so
python3 compare_numpy.py  # same pillars as NumPy?
python3 compare_f1.py     # same F1? needs a trained checkpoint
```

The TensorRT benchmark also needs `onnx`, `tensorrt` and an NVIDIA GPU. Build the CUDA kernel, then run `time_pipeline.py` and `trt_bench.py` from `src`.

## Data

- **Simulated:** 3,131 training frames and 1,035 validation frames from the Formula Student Driverless Simulator.
- **Real:** 379 training frames and 112 test frames from [coneScenes](https://github.com/Chalmers-Formula-Student/coneScenes), a LiDAR dataset shared by Formula Student teams. Some labels were carried over from nearby labeled frames.

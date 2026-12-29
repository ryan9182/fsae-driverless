# FSAE Driverless

Software I wrote for Virginia Tech Motorsports' first driverless race car. It finds cones in LiDAR scans and drives a simulated car around a track.

**Python, C++, CUDA, PyTorch, TensorRT, ROS2**

![The midline follower driving in the simulator](docs/demo.gif)

*One full lap in the simulator with no cones hit, shown at 4x speed. The real lap took about 42 seconds.*

## Highlights

- **0.94 F1 on real LiDAR the network never trained on**, up from 0.78 with simulated data alone. A detection only counts if it is within 15 cm of the cone and has the right color.
- **About 1 ms per scan** for preprocessing and inference on an RTX 4060 laptop, using CUDA and TensorRT.
- **13x faster preprocessing** (8.22 ms to 0.64 ms) from a CUDA kernel I wrote, checked against the NumPy version on 112 real scans.
- **A small network built for an embedded computer:** 376K parameters, about 85% fewer than the same layout with standard convolutions.

## What's here

| Folder | What it does |
|---|---|
| [`pointpillars/`](pointpillars) | The cone detector: network, training, evaluation and CUDA kernel |
| [`midline_follower/`](midline_follower) | The ROS2 node driving the car in the clip above |

These are selected parts. The full stack is in the team's private repo.

## What the detector sees

![Predictions on a held-out real frame](docs/prediction.png)

*A real scan the network never trained on. Left: LiDAR points, labeled cones and predictions. Right: how confident the network is.*

## Where it stands

- All of the real data comes from one track on one day, so 0.94 is for familiar conditions. The next test is a new track.
- The follower uses cone positions from the simulator. Driving on the network's own detections is next, then SLAM.
- Speeds were measured on a laptop. Nothing here has run on the car or been timed on its Jetson Orin Nano yet.

## Contact

Ryan Schoffstall, Computer Engineering, Virginia Tech
ryan.schoffstall@outlook.com

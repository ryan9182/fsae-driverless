import json
import numpy as np
import dataloading
import pillars

# configure dataset. You will have to change these settings if you are bringing in new data
DATASET_ROOT = "../data"

# simulated data the model trains on
SIM_TRAIN = [
    "training_vary_1117_010943",
    "comp1_vary_1117_011712",
    "comp2_vary_1117_012328",
]

# simulated data used to pick the checkpoint and threshold (unseen track)
SIM_VAL = ["comp3_vary_1117_012903"]


# Real data: one run on one track, split by position along the track.
# Everything past REAL_TEST_X is the TEST region. It is scored once after training, using
# the checkpoint and threshold picked on sim val. Nothing about it feeds back into training or
# model selection.

REAL_TEST_X = 18.0
REAL_BUFFER = 20.0      # frame-level gap between train and test car positions. Leakage is handled
                        # at the cone level (SEEN_RADIUS), so this only trades train data for test views
REAL_REPEAT = 3
USE_REAL_TRAIN = True   # False = sim-only model (the sim-to-real transfer number)


checkpoint_path = "../checkpoint.pt" if USE_REAL_TRAIN else "../checkpoint_sim_only.pt"

# Farthest a cone can be from the car and still land in the grid (corner of the 20 x 20 m window),
# plus a margin. Any test cone within this distance of a training-frame car position may have been
# seen during training, so the scorer ignores it.
SEEN_RADIUS = float(np.hypot(pillars.x_range, pillars.y_range / 2)) + 0.5

ODOM_IS_WORLD_IN_SENSOR = True

def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])

# (N, 2) points in the sensor frame -> (N, 2) points in the world frame.
def sensor_to_world(odom, pts, world_in_sensor=None):

    if world_in_sensor is None:
        world_in_sensor = ODOM_IS_WORLD_IN_SENSOR
    t = np.array([odom["x"], odom["y"]], dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if world_in_sensor:
        return (pts - t) @ _rot(-odom["yaw"]).T
    return pts @ _rot(odom["yaw"]).T + t


def car_xy(odom, world_in_sensor=None):
    return sensor_to_world(odom, np.zeros((1, 2)), world_in_sensor)[0]


# real data
lab_meta = json.load(open(f"{DATASET_ROOT}/lidar_points/metadata.json"))["data"]
prop_meta = json.load(open(f"{DATASET_ROOT}/lidar_points_prop/metadata.json"))["data"]
lab = dataloading.get_scene_frames(DATASET_ROOT, "lidar_points")
prop = dataloading.get_scene_frames(DATASET_ROOT, "lidar_points_prop")

real_frames = lab + prop
real_meta = lab_meta + prop_meta
# propagated frames inherit their keyframe's id, so a keyframe and its propagations never get split
real_key = [e["id"] for e in lab_meta] + [e["group"] for e in prop_meta]
real_xy = np.array([car_xy(e["odom"]) for e in real_meta])
lab_xy = real_xy[:len(lab_meta)]

test_ids = {e["id"] for e, xy in zip(lab_meta, lab_xy) if xy[0] > REAL_TEST_X}
is_test = np.array([k in test_ids for k in real_key])
test_xy = real_xy[is_test]

if len(test_xy):
    far = np.array([np.min(np.linalg.norm(test_xy - xy, axis=1)) > REAL_BUFFER for xy in real_xy])
else:
    far = np.ones(len(real_xy), dtype=bool)
is_train = ~is_test & far

real_test = [f for f, m in zip(real_frames, is_test) if m]
real_test_odom = [e["odom"] for e, m in zip(real_meta, is_test) if m]   # same order as real_test
real_train = [f for f, m in zip(real_frames, is_train) if m]
real_train_xy = real_xy[is_train]

# sim data
sim_train = [f for s in SIM_TRAIN for f in dataloading.get_scene_frames(DATASET_ROOT, s)]
sim_val = [f for s in SIM_VAL for f in dataloading.get_scene_frames(DATASET_ROOT, s)]

train_frames = sim_train + (real_train * REAL_REPEAT if USE_REAL_TRAIN else [])

# car positions the scorer must treat as sean in training. Also used for the sim-only model, so both
# models are scored on the same cones
seen_xy = real_train_xy


# creates a class to handle each dataset
def make_dataset(frames, augment=False, min_points=3):
    return dataloading.ConeScenesDataset(frames, augment=augment, min_points=min_points)



def _alignment_error(world_in_sensor, step=3, max_pairs=200):
    """Median distance between a frame's cones and the nearest cones of a nearby frame, both
    mapped into the world. The correct odom convention gives a small number (cones overlap);
    the wrong one gives meters."""
    errs = []
    for i in range(0, len(lab) - step, step):
        if len(errs) >= max_pairs:
            break
        a = np.array([c[:2] for c in dataloading.load_labels(lab[i][1])])
        b = np.array([c[:2] for c in dataloading.load_labels(lab[i + step][1])])
        if len(a) == 0 or len(b) == 0:
            continue
        wa = sensor_to_world(lab_meta[i]["odom"], a, world_in_sensor)
        wb = sensor_to_world(lab_meta[i + step]["odom"], b, world_in_sensor)
        d = np.sqrt(((wa[:, None] - wb[None]) ** 2).sum(-1)).min(1)
        errs.append(np.median(d))
    return float(np.median(errs)) if errs else float("nan")


if __name__ == "__main__":
    print("Odom convention check (lower is correct):")
    print(f"  world-in-sensor: {_alignment_error(True):.3f} m")
    print(f"  car-in-world:    {_alignment_error(False):.3f} m")
    print(f"  currently using: {'world-in-sensor' if ODOM_IS_WORLD_IN_SENSOR else 'car-in-world'}")
    print(f"\nReal frames: train {len(real_train)} | test {len(real_test)} | "
          f"dropped by buffer {int((~is_test & ~far).sum())}")
    print(f"Sim frames:  train {len(sim_train)} | val {len(sim_val)}")
    print(f"SEEN_RADIUS = {SEEN_RADIUS:.1f} m")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 7))
        for mask, name in ((is_train, "train"), (is_test, "test"), (~is_test & ~far, "dropped")):
            plt.scatter(real_xy[mask, 0], real_xy[mask, 1], s=4, label=name)
        plt.axis("equal"); plt.legend(); plt.title("Real car positions by split")
        plt.savefig("split_check.png", dpi=120)
        print("Saved split_check.png (should trace the track smoothly)")
    except ImportError:
        pass

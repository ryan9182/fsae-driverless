import json
import math
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import pillars

# max yaw rotation (degrees) used by augment. Also sets how wide the pre-crop in __getitem__ has to be
MAX_YAW = 15.0

# loads the location of each scene label pair into a list
def get_scene_frames(dataset_root, scene_name):
    scene_path = f"{dataset_root}/{scene_name}"
    with open(f"{scene_path}/metadata.json", "r") as f:
        meta = json.load(f)

    frames = []
    for entry in meta["data"]:
        point_file = f"{scene_path}/{entry['pointcloud']['file']}"
        label_file = f"{scene_path}/{entry['labels']['file']}"
        frames.append((point_file, label_file))

    return frames

# Index of the cone types. This is what our model is predicting
CONE_TYPE_TO_INDEX = {
    "Cone_Blue": 0,
    "Cone_Yellow": 1,
    "Cone_Orange" : 2,
    "Cone_Big": 3,
}

# tunrs one label into a list of cones
def load_labels(label_file):
    cones = []
    with open(label_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            x, y = float(parts[0]), float(parts[1])
            category = parts[7]
            type_idx = CONE_TYPE_TO_INDEX[category]
            cones.append((x, y, type_idx))

    return cones

# Read a coneScenes .bin point cloud file: (N, 4) float32, columns x, y, z, intensity.
def load_points(point_file):
    points = np.fromfile(point_file, dtype=np.float32).reshape(-1, 4)
    return points



# removes cones that are impossible to detect (less than x(3) points within 0.25 meters of labeled position)
def visible_cones(cones, points, min_points=3, radius=0.25):
    if min_points <= 0:
        return list(cones)

    if not cones or len(points) == 0:
        return []

    c = np.array([[x, y] for x, y, _ in cones], dtype=np.float32)
    xy = points[:, :2].astype(np.float32)
    keep = []
    for i in range(len(c)):
        near = (np.abs(xy[:, 0] - c[i, 0]) < radius) & (np.abs(xy[:, 1] - c[i, 1]) < radius)
        if near.sum() >= min_points:
            d2 = (xy[near, 0] - c[i, 0]) ** 2 + (xy[near, 1] - c[i, 1]) ** 2
            if (d2 < radius ** 2).sum() >= min_points:
                keep.append(cones[i])

    return keep

def augment(points, cones, rng):
    points = points.copy()
    cones = list(cones)

# mirrors left and right (blue and yellow swap sides). Helps increase track variety with limited data
    if rng.random() < 0.5:
        points[:, 1] = -points[:, 1]
        swap = {0: 1, 1: 0}
        cones = [(x, -y, swap.get(t, t)) for x, y, t in cones]

    # yaw rotation. adjust this because it can break some helpful cues for the car like right of car = yellow cones
    a = math.radians(rng.uniform(MAX_YAW, -MAX_YAW))
    ca, sa = math.cos(a), math.sin(a)
    x, y = points[:, 0].copy(), points[:, 1].copy()
    points[:, 0] = ca * x - sa * y
    points[:, 1] = sa * x + ca * y
    cones = [(ca * cx - sa * cy, sa * cx + ca * cy, t) for cx, cy, t in cones]

    #intensity jitter
    points[:, 3] *= rng.uniform(0.9, 1.1)

    keep = np.random.random(len(points)) >= rng.uniform(0.0, 0.3)
    points = points[keep]
    points[:, :3] += np.random.normal(0.0, 0.02, (len(points), 3)).astype(points.dtype)
    points[:, 2] += rng.uniform(-0.05, 0.05)
    return points, cones


# generate the gaussian bumps that help our model learn easier. This is another parameter to play around with that primarily effects recall
def generate_targets(cones, sigma):
    num_cells_x, num_cells_y = pillars.num_cells_x, pillars.num_cells_y
    pillar_size_x, pillar_size_y = pillars.pillar_size_x, pillars.pillar_size_y
    x_range, y_range = pillars.x_range, pillars.y_range

    classification_labels = np.zeros((4, num_cells_x, num_cells_y), dtype=np.float32)
    location_labels = np.zeros((2, num_cells_x, num_cells_y), dtype=np.float32)

    x_ids = np.arange(num_cells_x)
    y_ids = np.arange(num_cells_y)
    grid_x = (x_ids[:, None] + 0.5) * pillar_size_x
    grid_y = (y_ids[None, :] + 0.5) * pillar_size_y - (y_range / 2)

    for x, y, type_idx in cones:
        if not (0 < x < x_range and -(y_range / 2) < y < (y_range / 2)):
            continue

        dist_sq = (grid_x - x) ** 2 + (grid_y - y) ** 2
        bump = np.exp(-dist_sq / (2 * sigma ** 2)).astype(np.float32)
        classification_labels[type_idx] = np.maximum(classification_labels[type_idx], bump)

        peak_x_id = int(x // pillar_size_x)
        peak_y_id = int((y + y_range / 2) // pillar_size_y)
        if 0 <= peak_x_id < num_cells_x and 0 <= peak_y_id < num_cells_y:
            classification_labels[type_idx, peak_x_id, peak_y_id] = 1.0   # exact peak so ">0.99" always finds every cone
            pillar_center_x = (peak_x_id + 0.5) * pillar_size_x
            pillar_center_y = (peak_y_id + 0.5) * pillar_size_y - (y_range / 2)
            location_labels[0, peak_x_id, peak_y_id] = x - pillar_center_x
            location_labels[1, peak_x_id, peak_y_id] = y - pillar_center_y

    return (
        torch.from_numpy(classification_labels),
        torch.from_numpy(location_labels),
    )


class ConeScenesDataset(Dataset):
    def __init__(self, frame_list,
                 x_range=pillars.x_range, y_range=pillars.y_range,
                 num_cells_x=pillars.num_cells_x, num_cells_y=pillars.num_cells_y,
                 pillar_size_x=pillars.pillar_size_x, pillar_size_y=pillars.pillar_size_y,
                 max_points_per_pillar=pillars.max_points_per_pillar,
                 sigma=0.25, augment=False, min_points=3):
        self.frame_list = frame_list
        self.augment = augment          # True for training only
        self.min_points = min_points    # cones need this many LiDAR points to count as ground truth
        self.rng = random               # module-level: PyTorch reseeds it per DataLoader worker
        self.x_range, self.y_range = x_range, y_range
        self.num_cells_x, self.num_cells_y = num_cells_x, num_cells_y
        self.pillar_size_x, self.pillar_size_y = pillar_size_x, pillar_size_y
        self.max_points_per_pillar = max_points_per_pillar
        self.sigma = sigma

    def __len__(self):
        return len(self.frame_list)

    def __getitem__(self, idx):
        point_file, label_file = self.frame_list[idx]

        points = load_points(point_file)
        # pre-crop full 360 deg real scans: keep only what a +-MAX_YAW rotation could bring into the
        # 20 m crop window. The grid reaches 90 deg off forward (points right beside the car), so the
        # angle limit has to be 90 + MAX_YAW or the wedge beside the car gets cropped away
        r = np.hypot(points[:, 0], points[:, 1])
        ang = np.abs(np.degrees(np.arctan2(points[:, 1], points[:, 0])))
        points = points[(r < 23) & (ang < 90 + MAX_YAW)]
        cones = load_labels(label_file)

        if self.augment:
            points, cones = augment(points, cones, self.rng)

        points, ids = pillars.clean_and_assign(
            points,
            self.x_range,
            self.y_range,
            self.num_cells_x,
            self.num_cells_y,
        )

        pillar_tensor = pillars.select_points(
            points,
            ids,
            self.num_cells_x,
            self.num_cells_y,
            self.max_points_per_pillar,
            self.pillar_size_x,
            self.pillar_size_y,
        )
        pillar_tensor = torch.from_numpy(pillar_tensor).float()

        cones = visible_cones(cones, points, self.min_points)   
        classification_labels, location_labels = generate_targets(cones, self.sigma)

        return pillar_tensor, classification_labels, location_labels

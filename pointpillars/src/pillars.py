import numpy as np

# Sets how big the lidars vision is: (x always starts from 0 y is cut in half)
# Make sure these numbers play nice or it will mess up some things in the clean and assign function. So even integers and
# range / num cells is a clean distance like 0.2 M (Also has to be divisable by 4)
x_range = 20
y_range = 20
num_cells_y = 80
num_cells_x = 80
max_points_per_pillar = 24
pillar_size_x = x_range / num_cells_x
pillar_size_y = y_range / num_cells_y

# x, y, z, intensity, d_center_x, d_center_y
NUM_CHANNELS = 6  


# converts incoming points to numpy array
def pointcloud2_to_array(msg):
    from sensor_msgs_py.point_cloud2 import read_points_numpy   # only needed on the car, so training runs without ROS
    return read_points_numpy(msg, field_names=('x', 'y', 'z', 'intensity'), skip_nans=True)


# cleans points and assigns them to pillars. Each pillar recieves 1 number as a designator
# returns within range points and box ids
def clean_and_assign(points, x_range, y_range, num_cells_x, num_cells_y):
    x = points[:, 0]
    y = points[:, 1]
    mask = (x > 0) & (x < x_range) & (y > -(y_range / 2)) & (y < (y_range / 2))
    points = points[mask]

    # Do the index math in float64: float32 can round y + y_range/2 up to exactly y_range for points
    # sitting right at the edge, which pushes them one pillar past the grid
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)

    y_ids = ((y + y_range / 2) // (y_range / num_cells_y)).astype(np.int32)
    x_ids = (x // (x_range / num_cells_x)).astype(np.int32)

    # Safety net so an edge point can never index outside the grid
    y_ids = np.clip(y_ids, 0, num_cells_y - 1)
    x_ids = np.clip(x_ids, 0, num_cells_x - 1)
    ids = x_ids * num_cells_y + y_ids

    return points, ids

# picks random points from each bin and padds them if they aren't available
# Target shape: (6, num_pillars, max_points_per_pillar)
def select_points(points, ids, num_cells_x, num_cells_y, max_points_per_pillar, pillar_size_x, pillar_size_y):
    # Shuffle. This could possibly be removed later however I'm unsure if it will cause the model to plateu so leaving for now.
    perm = np.random.permutation(points.shape[0])
    points = points[perm]
    ids = ids[perm]

    # Sort
    order = np.argsort(ids, kind='stable')
    points_sorted = points[order]
    ids_sorted = ids[order]

    # Index of each point within its pillar
    unique_ids, start_idx, counts = np.unique(ids_sorted, return_index=True, return_counts=True)
    within_pillar_idx = np.arange(len(ids_sorted)) - np.repeat(start_idx, counts)

    x_id, y_id = divmod(ids_sorted, num_cells_y)
    x_p = (x_id + 0.5) * pillar_size_x
    y_p = (y_id + 0.5) * pillar_size_y - (num_cells_y * pillar_size_y) / 2   
    d_center_x = points_sorted[:, 0] - x_p
    d_center_y = points_sorted[:, 1] - y_p

    augmented_points = np.column_stack((points_sorted, d_center_x, d_center_y))

    # Cap at max_points_per_pillar
    keep = within_pillar_idx < max_points_per_pillar
    augmented_points = augmented_points[keep]
    within_pillar_idx = within_pillar_idx[keep]
    ids_kept = ids_sorted[keep]

    # Scatter into (channels, num_pillars, max_points_per_pillar)
    selected_points = np.zeros((NUM_CHANNELS, num_cells_x * num_cells_y, max_points_per_pillar), dtype=np.float32)
    selected_points[:, ids_kept, within_pillar_idx] = augmented_points.T

    return selected_points

import ctypes
import sys
import numpy as np

sys.path.insert(0, "../src")
import pillars as P
import dataloading as D
import parse_data as parse

NUM_PILLARS = P.num_cells_x * P.num_cells_y
MAX_PTS = P.max_points_per_pillar

float_array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
int_array = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
lib = ctypes.CDLL("./libpillars.so")
lib.run_pillarize.argtypes = [float_array, ctypes.c_int, float_array, int_array]
lib.run_pillarize.restype = None
lib.pillarize_init(200000)


# sort points so slot order doesn't matter
def sort_slots(pillar):
    return pillar[:, np.lexsort(pillar[:4])]


count_diff, compared, bad, worst = 0, 0, 0, 0.0
for point_file, _ in parse.real_test:
    pts = D.load_points(point_file)

    # CUDA
    out = np.zeros((P.NUM_CHANNELS, NUM_PILLARS, MAX_PTS), dtype=np.float32)
    count = np.zeros(NUM_PILLARS, dtype=np.int32)
    lib.run_pillarize(pts, len(pts), out, count)

    # NumPy
    cropped, ids = P.clean_and_assign(pts, P.x_range, P.y_range, P.num_cells_x, P.num_cells_y)
    ref_count = np.bincount(ids, minlength=NUM_PILLARS)
    ref = P.select_points(cropped, ids, P.num_cells_x, P.num_cells_y, MAX_PTS, P.pillar_size_x, P.pillar_size_y)

    same = count == ref_count
    count_diff += int((~same).sum())

    # skip full pillars since each version keeps different points
    for i in np.nonzero(same & (ref_count > 0) & (ref_count <= MAX_PTS))[0]:
        err = float(np.abs(sort_slots(out[:, i]) - sort_slots(ref[:, i])).max())
        compared += 1
        bad += err > 1e-4
        worst = max(worst, err)

print(f"scans: {len(parse.real_test)}")
print(f"pillars with a different count: {count_diff}")
print(f"pillars compared: {compared} | wrong: {bad} | biggest difference: {worst:.7f}")
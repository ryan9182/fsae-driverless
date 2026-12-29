import ctypes
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "../src")
import pillars as P
import parse_data as parse
from model import PointPillars
from evaluate import evaluate, summarize, _fmt, EVAL_MIN_POINTS

NUM_PILLARS = P.num_cells_x * P.num_cells_y
MAX_PTS = P.max_points_per_pillar

float_array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
int_array = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
lib = ctypes.CDLL("./libpillars.so")
lib.run_pillarize.argtypes = [float_array, ctypes.c_int, float_array, int_array]
lib.run_pillarize.restype = None
lib.pillarize_init(200000)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PointPillars().to(device)
ckpt = torch.load(parse.checkpoint_path, map_location=device)
model.load_state_dict(ckpt["model_state_dict"])

filled, full = 0, 0


# same inputs and output as select_points
def cuda_select_points(points, *args):
    global filled, full
    points = np.ascontiguousarray(points, dtype=np.float32)
    out = np.zeros((P.NUM_CHANNELS, NUM_PILLARS, MAX_PTS), dtype=np.float32)
    count = np.zeros(NUM_PILLARS, dtype=np.int32)
    lib.run_pillarize(points, len(points), out, count)
    filled += int((count > 0).sum())
    full += int((count > MAX_PTS).sum())
    return out


def score(name):
    # no workers, so the kernel runs in this process
    loader = DataLoader(parse.make_dataset(parse.real_test, min_points=EVAL_MIN_POINTS), batch_size=8)
    counts, n_scored, _ = evaluate(model, loader, device, poses=parse.real_test_odom, seen_xy=parse.seen_xy)
    print(f"{name}: {_fmt(summarize(counts, ckpt['threshold']))} | cones scored {n_scored}")


score("NumPy")
P.select_points = cuda_select_points
score("CUDA ")
print(f"pillars with more than {MAX_PTS} points: {full} of {filled}")
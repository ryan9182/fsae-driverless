import torch
from torch.utils.data import DataLoader
import parse_data as parse
from model import PointPillars
from evaluate import evaluate, summarize, _fmt, EVAL_MIN_POINTS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PointPillars().to(device)
# shuffle must stay False: evaluate() lines samples up with parse.real_test_odom by position
real_test_loader = DataLoader(parse.make_dataset(parse.real_test, min_points=EVAL_MIN_POINTS), shuffle=False,
                              batch_size=8, num_workers=4, pin_memory=True)

ckpt = torch.load(parse.checkpoint_path, map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
th = ckpt["threshold"]


class Half(torch.nn.Module):
    """Runs the model in FP16 but hands evaluate() FP32 outputs like it expects."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        c, l = self.m(x.half())
        return c.float(), l.float()


def run(name, m):
    counts, n_scored, _ = evaluate(m, real_test_loader, device,
                                   poses=parse.real_test_odom, seen_xy=parse.seen_xy)
    print(f"{name}: {_fmt(summarize(counts, th))} | cones scored {n_scored}")


run("FP32", model.float())   # FP32 first, before anything converts the weights
run("FP16", Half(model.half()))

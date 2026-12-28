import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
import pillars
import parse_data as parse

# 0 = score every labeled cone, even ones with almost no LiDAR points
EVAL_MIN_POINTS = 0   


def _match(p_xy, g_xy, match_distance):
    if len(p_xy) == 0 or len(g_xy) == 0:
        return 0
    dist = np.sqrt(((p_xy[:, None, :] - g_xy[None, :, :]) ** 2).sum(-1))
    pi, gi = linear_sum_assignment(dist)
    return int((dist[pi, gi] < match_distance).sum())


# true for sensor frame points whose world position no training frame could have seen
def _unseen(odom, x, y, seen_xy):
    if len(x) == 0:
        return np.zeros(0, dtype=bool)
    w = parse.sensor_to_world(odom, np.c_[x, y])
    d = np.sqrt(((w[:, None, :] - seen_xy[None, :, :]) ** 2).sum(-1)).min(axis=1)
    return d > parse.SEEN_RADIUS


THRESHOLDS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)


# Runs the model over the loader and returns raw TP/FP/FN counts at every threshold.
# Picking a threshold is done separately in summarize(), so the test set never chooses its own threshold.
# poses / seen_xy (real test only): ignore any cone or prediction a training frame could have seen.
def evaluate(model, test_loader, device, match_distance=0.15, poses=None, seen_xy=None):
    model.eval()
    ps_x = pillars.pillar_size_x
    ps_y = pillars.pillar_size_y
    y_off = pillars.y_range / 2   # grid column 0 sits at y = -y_range/2 in the sensor frame
    use_filter = poses is not None and seen_xy is not None and len(seen_xy) > 0

    counts = {t: {"tp": 0, "fp": 0, "fn": 0, "tp_any": 0, "fp_any": 0, "fn_any": 0} for t in THRESHOLDS}
    n_scored, n_ignored, start = 0, 0, 0

    with torch.no_grad():
        for images, classification_labels, location_labels in test_loader:
            images = images.to(device, non_blocking=True)
            classification, location = model(images)
            confidence = torch.sigmoid(classification)

            best_conf, best_cls = confidence.max(dim=1)
            pooled = nn.functional.max_pool2d(best_conf.unsqueeze(1), 3, 1, 1).squeeze(1)
            peaks = (best_conf == pooled) & (best_conf > min(THRESHOLDS))
            b, r, c = torch.nonzero(peaks, as_tuple=True)
            conf = best_conf[b, r, c].cpu().numpy()
            cls = best_cls[b, r, c].cpu().numpy()
            px = (ps_x * (r + 0.5) + location[b, 0, r, c]).cpu().numpy()
            py = (ps_y * (c + 0.5) - y_off + location[b, 1, r, c]).cpu().numpy()
            b = b.cpu().numpy()

            gb, gt, gr, gc = torch.nonzero(classification_labels.eq(1), as_tuple=True)
            gx = (ps_x * (gr + 0.5) + location_labels[gb, 0, gr, gc]).numpy()
            gy = (ps_y * (gc + 0.5) - y_off + location_labels[gb, 1, gr, gc]).numpy()
            gb, gt = gb.numpy(), gt.numpy()

            for i in range(images.shape[0]):
                p_idx = np.nonzero(b == i)[0]
                g_idx = np.nonzero(gb == i)[0]

                if use_filter:
                    odom = poses[start + i]
                    p_idx = p_idx[_unseen(odom, px[p_idx], py[p_idx], seen_xy)]
                    g_keep = _unseen(odom, gx[g_idx], gy[g_idx], seen_xy)
                    n_ignored += int((~g_keep).sum())
                    g_idx = g_idx[g_keep]
                n_scored += len(g_idx)

                g_xy = np.c_[gx[g_idx], gy[g_idx]]
                for th in THRESHOLDS:
                    p_t = p_idx[conf[p_idx] > th]
                    k = counts[th]
                    # color blind
                    tp = _match(np.c_[px[p_t], py[p_t]], g_xy, match_distance)
                    k["tp_any"] += tp; k["fp_any"] += len(p_t) - tp; k["fn_any"] += len(g_idx) - tp

                    # color aware
                    for t in range(classification_labels.shape[1]):
                        pm = p_t[cls[p_t] == t]
                        gm = g_idx[gt[g_idx] == t]
                        tp = _match(np.c_[px[pm], py[pm]], np.c_[gx[gm], gy[gm]], match_distance)
                        k["tp"] += tp; k["fp"] += len(pm) - tp; k["fn"] += len(gm) - tp

            start += images.shape[0]

    return counts, n_scored, n_ignored


# threshold=None picks the best threshold (only ever do this on sim val).
# Pass a threshold to score at that fixed value (what the real test uses).
def summarize(counts, threshold=None):
    def prf(tp, fp, fn):
        p = tp / (tp + fp + 1e-8); r_ = tp / (tp + fn + 1e-8)
        return p, r_, 2 * p * r_ / (p + r_ + 1e-8)

    best = None
    for th in (THRESHOLDS if threshold is None else [threshold]):
        k = counts[th]
        p, r_, f = prf(k["tp"], k["fp"], k["fn"])
        _, _, f_any = prf(k["tp_any"], k["fp_any"], k["fn_any"])
        if best is None or f > best["f1"]:
            best = {"threshold": float(th), "precision": float(p), "recall": float(r_),
                    "f1": float(f), "f1_colorblind": float(f_any)}
    return best


def _fmt(s):
    return (f"th {s['threshold']:.2f} | P {s['precision']:.4f} R {s['recall']:.4f} "
            f"F1 {s['f1']:.4f} | colour-blind F1 {s['f1_colorblind']:.4f}")

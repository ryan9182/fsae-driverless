import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import parse_data as parse
from model import PointPillars
from evaluate import evaluate, summarize, _fmt, EVAL_MIN_POINTS

# fixed seed so a run can be repeated
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# configure device settings
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

loader_kw = dict(batch_size=8, num_workers=4, pin_memory=True, persistent_workers=True)
train_loader = DataLoader(parse.make_dataset(parse.train_frames, augment=True), shuffle=True, **loader_kw)
sim_val_loader = DataLoader(parse.make_dataset(parse.sim_val, min_points=EVAL_MIN_POINTS), shuffle=False, **loader_kw)
# shuffle must stay False: evaluate() lines samples up with parse.real_test_odom by position
real_test_loader = DataLoader(parse.make_dataset(parse.real_test, min_points=EVAL_MIN_POINTS), shuffle=False, **loader_kw)
n_real = len(parse.real_train) * parse.REAL_REPEAT if parse.USE_REAL_TRAIN else 0
print(f"train {len(parse.train_frames)} (sim {len(parse.sim_train)} + real {n_real}) | "
      f"sim val {len(parse.sim_val)} | real test {len(parse.real_test)}")


# set up training varaiables
model = PointPillars().to(device)
nn.init.constant_(model.classification_head[-1].bias, -4.5)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
location_loss = nn.SmoothL1Loss(reduction='none')


# custom loss function. Due to the high number of empty cells if we use standard cross entropy loss our model will cheat and predict no cone
# everywhere. We will get around this by only focusing on the two elements that matter. That is false predictions in places that do not have cones
# and missing predictions in plaecs that do. We will accomplish this using focal loss. Its from centernet if you want to read the paper
def focal_loss(logits, target, alpha=2, beta=4):
    pred = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1.0 - pos
    pos_loss = torch.log(pred) * (1 - pred) ** alpha * pos
    neg_loss = torch.log(1 - pred) * pred ** alpha * (1 - target) ** beta * neg
    num_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


# model training setup
def train(model, train_loader, optimizer, device):
    model.train()

    for batch_idx, (images, classification_labels, location_labels) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        classification_labels = classification_labels.to(device, non_blocking=True)
        location_labels = location_labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        classification, location = model(images)

        mask = classification_labels.eq(1).any(dim=1, keepdim=True).float()
        loc_loss_raw = location_loss(location, location_labels)
        loc_loss = (loc_loss_raw * mask).sum() / mask.sum().clamp(min=1)

        cls_loss = focal_loss(classification, classification_labels)
        loss = cls_loss + loc_loss

        loss.backward()
        optimizer.step()

        if batch_idx % 100 == 0:
            print(f"Batch {batch_idx}, Loss: {loss.item():.4f}  (heatmap {cls_loss.item():.4f}, offset {loc_loss.item():.4f})")


num_epochs = 25
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)


if __name__ == "__main__":
    best = None

    # Model selection uses SIM VAL ONLY. Real test is not looked at until training is finished.
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        train(model, train_loader, optimizer, device)
        counts, _, _ = evaluate(model, sim_val_loader, device)
        s = summarize(counts)
        print(f"  sim val: {_fmt(s)}")
        scheduler.step()

        if best is None or s["f1"] > best["f1"]:
            best = s
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "threshold": s["threshold"],
                "sim_val": s,
                "use_real_train": parse.USE_REAL_TRAIN,
            }, parse.checkpoint_path)
            print(f"  New best sim val F1 ({s['f1']:.4f}) -- checkpoint saved.")

    # One-time real test with the checkpoint and threshold chosen on sim val
    ckpt = torch.load(parse.checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    counts, n_scored, n_ignored = evaluate(
        model, real_test_loader, device,
        poses=parse.real_test_odom, seen_xy=parse.seen_xy)
    r = summarize(counts, ckpt["threshold"])

    print(f"\nTraining done. Best sim val (epoch {ckpt['epoch']+1}): {_fmt(ckpt['sim_val'])}")
    print(f"REAL TEST ({'sim + real' if parse.USE_REAL_TRAIN else 'sim only'}): {_fmt(r)}")
    print(f"  cones scored: {n_scored} | ignored as seen-in-training: {n_ignored} | "
          f"frames: {len(parse.real_test)}")

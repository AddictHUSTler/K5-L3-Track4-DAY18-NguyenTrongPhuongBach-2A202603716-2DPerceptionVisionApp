"""Fine-tune ResNet18 on train, pick the best epoch by val macro-F1. Run from repo root."""
import argparse, csv, time, torch
from torchvision import datasets
from torch.utils.data import DataLoader
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="main")          # main = the submitted model
ap.add_argument("--no-aug", action="store_true")   # experiment: no augmentation
ap.add_argument("--freeze", action="store_true")   # experiment: train only the last layer
a = ap.parse_args()
LOG = "docs/train-log.csv" if a.name == "main" else f"docs/exp/{a.name}-log.csv"
WEIGHTS = "models/final.pt" if a.name == "main" else f"runs/{a.name}.pt"
import pathlib; pathlib.Path(LOG).parent.mkdir(exist_ok=True); pathlib.Path(WEIGHTS).parent.mkdir(exist_ok=True)
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
tr = datasets.ImageFolder("dataset/beans/train", EVAL_TF if a.no_aug else TRAIN_TF)
va = datasets.ImageFolder("dataset/beans/validation", EVAL_TF)
assert tr.classes == CLASSES
tl = DataLoader(tr, 32, shuffle=True, num_workers=4)
vl = DataLoader(va, 64, num_workers=4)
m = make_model().to(dev)
if a.freeze:
    for n, p in m.named_parameters(): p.requires_grad = n.startswith("fc.")
EPOCHS = 10
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
best, t0 = -1, time.time()
with open(LOG, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["epoch", "train_loss", "val_macro_f1", "val_acc", "seconds"])
    for ep in range(1, EPOCHS + 1):
        m.train(); tot = 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            loss = torch.nn.functional.cross_entropy(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(x)
        sch.step()
        m.eval(); P, Y = [], []
        with torch.no_grad():
            for x, y in vl:
                P += m(x.to(dev)).argmax(1).cpu().tolist(); Y += y.tolist()
        f1, _ = macro_f1(Y, P); acc = sum(a == b for a, b in zip(Y, P)) / len(Y)
        w.writerow([ep, round(tot / len(tr), 4), round(f1, 4), round(acc, 4), round(time.time() - t0)]); f.flush()
        print(ep, round(tot / len(tr), 4), round(f1, 4), round(acc, 4))
        if f1 > best:
            best = f1; torch.save(m.state_dict(), WEIGHTS)
print("best val macro-F1", best)

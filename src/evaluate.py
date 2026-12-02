"""Measure models/final.pt once on the Beans test set. Writes docs/test-metrics.txt and docs/errors/. Run from repo root."""
import pathlib, torch
from PIL import Image, ImageDraw
from common import *

dev = "cuda" if torch.cuda.is_available() else "cpu"
m = make_model(False); m.load_state_dict(torch.load("models/final.pt", map_location=dev)); m.to(dev).eval()
files = sorted(pathlib.Path("dataset/beans/test").glob("*/*.jpg"))
Y, P, errs = [], [], []
with torch.no_grad():
    for f in files:
        pr = m(EVAL_TF(Image.open(f).convert("RGB")).unsqueeze(0).to(dev)).softmax(1)[0].cpu()
        y, p = CLASSES.index(f.parent.name), int(pr.argmax())
        Y.append(y); P.append(p)
        if y != p: errs.append((f, y, p, float(pr[p])))
f1, per = macro_f1(Y, P)
acc = sum(a == b for a, b in zip(Y, P)) / len(Y)
conf = [[sum(a == i and b == j for a, b in zip(Y, P)) for j in range(3)] for i in range(3)]
out = [f"Kết quả test: Macro-F1 = {f1:.4f}", f"Accuracy = {acc:.4f}", f"Số ảnh test = {len(Y)}, số lỗi = {len(errs)}", "Không dùng ngưỡng, lấy lớp có xác suất cao nhất."]
out += [f"F1 {c} = {x:.4f}" for c, x in zip(CLASSES, per)]
out += ["Confusion matrix (hàng = nhãn thật, cột = dự đoán), thứ tự: " + ", ".join(CLASSES)] + [str(r) for r in conf]
out += [f"LỖI {f.name}: thật={CLASSES[y]}, đoán={CLASSES[p]}, prob={q:.2f}" for f, y, p, q in errs]
pathlib.Path("docs/test-metrics.txt").write_text("\n".join(out) + "\n")
pathlib.Path("docs/errors").mkdir(exist_ok=True)
for f, y, p, q in errs:
    im = Image.open(f).convert("RGB").resize((384, 384)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 384, 28], fill="white"); d.text((4, 8), f"true {CLASSES[y]} / pred {CLASSES[p]} ({q:.2f})", fill="black")
    im.save(f"docs/errors/{f.stem}.jpg")
print("\n".join(out))

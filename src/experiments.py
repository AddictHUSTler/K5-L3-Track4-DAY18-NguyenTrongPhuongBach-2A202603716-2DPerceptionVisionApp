"""Section 6. Test is measured once per variant, after each variant is fixed on val. Run from repo root."""
import pathlib, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from common import *

dev = "cuda" if torch.cuda.is_available() else "cpu"
def files(split): return sorted(pathlib.Path(f"dataset/beans/{split}").glob("*/*.jpg"))
def labels(fs): return [CLASSES.index(f.parent.name) for f in fs]
VAL, TEST = files("validation"), files("test")

def run_resnet(weights, fs):
    m = make_model(False); m.load_state_dict(torch.load(weights, map_location=dev)); m.to(dev).eval(); P = []
    with torch.no_grad():
        for f in fs: P.append(int(m(EVAL_TF(Image.open(f).convert("RGB")).unsqueeze(0).to(dev)).argmax()))
    return P

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
NAMES = {"angular_leaf_spot": ["a bean leaf with angular leaf spot disease", "a bean leaf with small angular brown spots"],
         "bean_rust": ["a bean leaf with rust disease", "a bean leaf with small rust pustules"],
         "healthy": ["a healthy green bean leaf", "a bean leaf with no disease"]}
def run_clip(template_idx, fs):
    text = [NAMES[c][template_idx] for c in CLASSES]; P = []
    with torch.no_grad():
        for f in fs:
            inp = proc(text=text, images=Image.open(f).convert("RGB"), return_tensors="pt", padding=True).to(dev)
            P.append(int(clip(**inp).logits_per_image.argmax()))
    return P

yv, yt = labels(VAL), labels(TEST)
out = []
def report(name, y, p): f1, _ = macro_f1(y, p); acc = sum(a == b for a, b in zip(y, p)) / len(y); return f1, acc

# zero-shot: pick the prompt set on val, then test once
val_scores = {i: report("", yv, run_clip(i, VAL))[0] for i in range(2)}
best_i = max(val_scores, key=val_scores.get)
zs_val = val_scores[best_i]
zs_test = report("", yt, run_clip(best_i, TEST))
out.append(f"zero-shot CLIP ViT-B/32, prompt set {best_i} (val macro-F1 per prompt set: {val_scores}) | val macro-F1 {zs_val:.4f} | test macro-F1 {zs_test[0]:.4f}, accuracy {zs_test[1]:.4f}")
for name, w in [("main (augmentation, full fine-tune)", "models/final.pt"), ("no augmentation", "runs/noaug.pt"), ("frozen backbone", "runs/frozen.pt")]:
    v = report(name, yv, run_resnet(w, VAL)); t = report(name, yt, run_resnet(w, TEST))
    out.append(f"{name} | val macro-F1 {v[0]:.4f} | test macro-F1 {t[0]:.4f}, accuracy {t[1]:.4f}")
pathlib.Path("docs/exp/results.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))

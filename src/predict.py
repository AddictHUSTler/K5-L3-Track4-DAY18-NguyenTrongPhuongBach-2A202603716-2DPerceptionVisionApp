import torch
from PIL import Image
from common import *

ADVICE = {
    "angular_leaf_spot": "Đốm góc: bệnh do vi khuẩn/nấm, nên bỏ lá bệnh, tránh tưới lên lá và luân canh.",
    "bean_rust": "Gỉ sắt: bệnh do nấm, nên tỉa lá bệnh, giữ ruộng thoáng và hỏi cán bộ khuyến nông về thuốc phù hợp.",
    "healthy": "Lá khỏe: chưa thấy dấu hiệu bệnh.",
}
THRESHOLD = 0.70  # below this the app refuses to name a disease

_dev = "cuda" if torch.cuda.is_available() else "cpu"
_m = make_model(False)
_m.load_state_dict(torch.load("models/final.pt", map_location=_dev)); _m.to(_dev).eval()

def predict(img: Image.Image):
    """Return (probs per class, message)."""
    with torch.no_grad():
        pr = _m(EVAL_TF(img.convert("RGB")).unsqueeze(0).to(_dev)).softmax(1)[0].cpu()
    probs = {c: float(p) for c, p in zip(CLASSES, pr)}
    top = max(probs, key=probs.get)
    if probs[top] < THRESHOLD:
        return probs, f"Không chắc ({probs[top]:.0%}). Chụp lại gần hơn, đủ sáng, một lá rõ nét, hoặc nhờ cán bộ khuyến nông xem."
    return probs, f"{top} ({probs[top]:.0%}). {ADVICE[top]}"

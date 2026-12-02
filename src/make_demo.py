"""Render demo cards (image + app output) into docs/demo/. Run from repo root."""
import pathlib
from PIL import Image, ImageDraw
from predict import predict

pathlib.Path("docs/demo").mkdir(parents=True, exist_ok=True)
for cls, name in [("angular_leaf_spot", "test_0010"), ("bean_rust", "test_0060"), ("healthy", "test_0100")]:
    im = Image.open(f"dataset/beans/test/{cls}/{name}.jpg").convert("RGB")
    probs, msg = predict(im)
    card = Image.new("RGB", (640, 520), "white"); card.paste(im.resize((400, 400)), (120, 10)); d = ImageDraw.Draw(card)
    d.text((10, 420), "Xac suat: " + ", ".join(f"{k} {v:.2f}" for k, v in probs.items()), fill="black")
    d.text((10, 445), "Ket luan: " + msg.split(". ")[0], fill="black")
    card.save(f"docs/demo/{cls}.png")
    print(cls, probs, msg)

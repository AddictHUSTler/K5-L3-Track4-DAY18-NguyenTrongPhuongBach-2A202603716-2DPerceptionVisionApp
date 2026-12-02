"""Download Beans (AI-Lab-Makerere/beans, MIT) into dataset/beans/<split>/<class>/. Run from repo root."""
import io, pathlib, urllib.request
import pandas as pd
from PIL import Image

BASE = "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data/"
CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
tmp = pathlib.Path("dataset/raw")
tmp.mkdir(parents=True, exist_ok=True)

for split in ["train", "validation", "test"]:
    pq = tmp / f"beans-{split}.parquet"
    if not pq.exists():
        urllib.request.urlretrieve(f"{BASE}{split}-00000-of-00001.parquet", pq)
    df = pd.read_parquet(pq)
    counts = {c: 0 for c in CLASSES}
    for i, row in df.iterrows():
        cls = CLASSES[row["labels"]]
        out = pathlib.Path("dataset/beans") / split / cls
        out.mkdir(parents=True, exist_ok=True)
        Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(out / f"{split}_{i:04d}.jpg", quality=95)
        counts[cls] += 1
    print(split, counts)

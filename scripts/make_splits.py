"""Write dataset/splits.csv, check duplicates across splits, draw test images with labels for review. Run from repo root."""
import csv, hashlib, pathlib, collections
from PIL import Image, ImageDraw

root = pathlib.Path("dataset/beans")
rows = []
for split in ["train", "validation", "test"]:
    for p in sorted((root / split).glob("*/*.jpg")):
        h = hashlib.md5(p.read_bytes()).hexdigest()
        rows.append((str(p), p.parent.name, "val" if split == "validation" else split, h))

with open("dataset/splits.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "class", "split", "md5"])
    w.writerows(rows)

by_hash = collections.defaultdict(set)
for _, _, s, h in rows:
    by_hash[h].add(s)
leaks = sum(len(v) > 1 for v in by_hash.values())
print("images:", collections.Counter(r[2] for r in rows), "| hashes shared across splits:", leaks)

test = [r for r in rows if r[2] == "test"]
cols, size = 8, 160
sheets = (len(test) + 63) // 64
for k in range(sheets):
    part = test[k * 64:(k + 1) * 64]
    sheet = Image.new("RGB", (cols * size, ((len(part) + cols - 1) // cols) * (size + 14)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (f, c, _, _) in enumerate(part):
        x, y = (i % cols) * size, (i // cols) * (size + 14)
        sheet.paste(Image.open(f).resize((size, size)), (x, y + 14))
        d.text((x + 2, y + 1), f"{pathlib.Path(f).stem[-4:]} {c}", fill="black")
    sheet.save(f"docs/test-labels-{k + 1}.jpg", quality=85)
print("sheets:", sheets)

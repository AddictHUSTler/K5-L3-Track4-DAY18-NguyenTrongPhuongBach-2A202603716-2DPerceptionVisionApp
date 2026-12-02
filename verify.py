"""Kiểm tra trước khi nộp. Chỉ kiểm tra những thứ bắt buộc, không quan tâm bạn dùng công nghệ gì.

    python verify.py

FAIL: REPORT.md thiếu mục hoặc còn để trống, mục 4 không có con số nào, không tìm thấy demo.
INFO: vài gợi ý để report tốt hơn (không trừ điểm).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SECTIONS = ["Ý tưởng", "Dữ liệu", "Model", "Đo trung thực", "App", "Thử nghiệm", "Hạn chế", "Cách chạy"]
DEMO_EXT = {".gif", ".mp4", ".webm", ".mov", ".png", ".jpg", ".jpeg"}


def sections(text: str) -> dict[str, str]:
    parts = re.split(r"^##\s+", text, flags=re.M)[1:]
    out = {}
    for p in parts:
        head, _, body = p.partition("\n")
        body = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith(">")).strip()
        out[head.strip()] = body
    return out


def main() -> int:
    fails, infos = [], []
    rp = ROOT / "REPORT.md"
    if not rp.exists():
        print("FAIL  không có REPORT.md")
        return 1
    text = rp.read_text(encoding="utf-8")
    sec = sections(text)
    found = {}
    for name in SECTIONS:
        key = next((h for h in sec if name.lower() in h.lower()), None)
        found[name] = sec.get(key, "") if key else None
        if key is None:
            fails.append(f"REPORT thiếu mục “{name}”")
        elif name != "Thử nghiệm" and len(found[name].split()) < 10:
            fails.append(f"mục “{name}” gần như trống ({len(found[name].split())} từ)")
    if text.lstrip().startswith("# <"):
        fails.append("đặt tên app ở dòng tiêu đề đầu REPORT")
    measure = found.get("Đo trung thực") or ""
    if not re.search(r"\d", measure):
        fails.append("mục “Đo trung thực” chưa có con số nào")
    demos = [p for p in (ROOT / "docs").rglob("*") if p.suffix.lower() in DEMO_EXT] if (ROOT / "docs").exists() else []
    links = re.findall(r"https?://\S+", (found.get("App") or "") + (found.get("Cách chạy") or ""))
    if not demos and not links:
        fails.append("không thấy demo: thêm ảnh/GIF/video vào docs/ hoặc dán link trong mục App")
    if found.get("Cách chạy") is not None and "```" not in text.split("Cách chạy", 1)[-1]:
        infos.append("mục “Cách chạy” nên có khối lệnh ``` để người khác copy")
    if not re.search(r"(?i)\b(val|test|chưa thấy|held.?out)\b", measure):
        infos.append("mục 4 nên nói rõ số đo là trên test và test được tách thế nào")
    if len(re.findall(r"!\[", measure)) < 1:
        infos.append("mục 4 nên có ảnh ví dụ model sai (![...](docs/...))")
    big = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and p.stat().st_size > 50e6]
    for p in big:
        fails.append(f"file > 50 MB: {p.relative_to(ROOT)} (để trên Drive / Hugging Face / Release, dán link)")
    for f in fails:
        print("FAIL ", f)
    for i in infos:
        print("INFO ", i)
    print(f"\n{'CHƯA ĐỦ' if fails else 'ĐỦ ĐỂ NỘP'} · {len(fails)} lỗi, {len(demos)} file demo, {len(links)} link")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

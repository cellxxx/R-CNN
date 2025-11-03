import os
import json
from PIL import Image, ImageDraw, ImageFont

# Папки
IMG_DIR   = "data/debug"
ANN_FILE  = os.path.join(IMG_DIR, "annot.json")
OUTPUT_DIR = "debug"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Загружаем аннотации
with open(ANN_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# Маппинг image_id → file_name
images = {img["id"]: img for img in data["images"]}
# Группируем аннотации по image_id
anns = {}
for a in data["annotations"]:
    anns.setdefault(a["image_id"], []).append(a)

# Опционально: шрифт для текста
try:
    font = ImageFont.truetype("arial.ttf", size=16)
except:
    font = None

# Цвета для классов
colors = {
    "broken_contour": "red",
    "short_circuit": "blue",
    "missing_connection_dot": "green",
    # добавьте, если нужно
}

for img_id, info in images.items():
    path = os.path.join(IMG_DIR, info["file_name"])
    img = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(img)

    for ann in anns.get(img_id, []):
        x, y, w, h = ann["bbox"]
        cls = ann["category_name"]
        c = colors.get(cls, "yellow")
        # рисуем рамку
        draw.rectangle([x, y, x + w, y + h], outline=c, width=3)
        # подписываем класс
        text = cls
        draw.text((x, y - 16), text, fill=c, font=font)

    out_path = os.path.join(OUTPUT_DIR, info["file_name"])
    img.save(out_path)
    print(f"Saved debug image: {out_path}")

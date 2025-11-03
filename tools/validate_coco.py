import json, os
from PIL import Image

ANN = "data/test/annotations_test.json"
IMDIR = "data/test/images"

data = json.load(open(ANN, "r", encoding="utf-8"))

img_ids = {im["id"] for im in data["images"]}
cat_ids = {c["id"] for c in data["categories"]}
fn_by_id = {im["id"]: im["file_name"] for im in data["images"]}
size_by_id = {}
for im in data["images"]:
    p = os.path.join(IMDIR, im["file_name"])
    w, h = Image.open(p).size
    size_by_id[im["id"]] = (w, h)

errs = []
seen_ann = set()
for ann in data["annotations"]:
    aid = ann["id"]
    if aid in seen_ann: errs.append(f"dup ann id {aid}")
    seen_ann.add(aid)

    iid = ann["image_id"]
    if iid not in img_ids: errs.append(f"ann {aid}: unknown image_id {iid}")

    cid = ann.get("category_id")
    cname = ann.get("category_name")
    if cid is None and cname is None:
        errs.append(f"ann {aid}: need category_id or category_name")

    x,y,w,h = ann["bbox"]
    W,H = size_by_id[iid]
    if w<=0 or h<=0: errs.append(f"ann {aid}: non-positive bbox size {w}x{h}")
    if not(0 <= x < W and 0 <= y < H): errs.append(f"ann {aid}: bbox starts outside image")
    if x+w > W+1e-6 or y+h > H+1e-6: errs.append(f"ann {aid}: bbox exceeds image bounds")

# 3) отчёт
if errs:
    print("❌ Ошибки:")
    print("\n".join(errs))
else:
    print("✅ COCO ok: ids, bbox и границы валидны")

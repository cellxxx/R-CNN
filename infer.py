import os, json, argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_tensor
import yaml

from src.models import get_detection_model

# --- утилита: ограничиваем размер до инференса (экономит память/время)
def limit_max_side(img: Image.Image, max_side=2000):
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img, 1.0
    scale = max_side / float(m)
    img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
    return img, scale

def load_model(weights_path: str, cfg_path: str, device: str = "cpu"):
    cfg = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))
    classes = cfg["model"]["error_classes"]  # ['background', 'broken_contour', ...]
    num_classes = cfg["model"]["num_classes"]

    model = get_detection_model(
        num_classes=num_classes,
        pretrained=False,
        model_type=cfg["model"]["model_type"]
    ).to(device)

    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    # ослабим пороги на старте (можно подкрутить ниже в args)
    if hasattr(model, "roi_heads"):
        model.roi_heads.score_thresh = 0.05  # базовый порог
        # model.roi_heads.nms_thresh = 0.7  # при желании
    return model, classes

def infer_folder(
    images_dir: str,
    out_dir: str,
    weights: str = "checkpoints/best.pth",
    cfg_path: str = "config/train.yaml",
    device: str = "cpu",
    score_thresh: float = 0.05,
    max_side: int = 2000,
):
    os.makedirs(out_dir, exist_ok=True)
    model, classes = load_model(weights, cfg_path, device)

    results_csv = []
    for img_path in sorted(Path(images_dir).glob("*")):
        if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            continue

        # загрузка и даунскейл
        pil = Image.open(img_path).convert("RGB")
        pil_scaled, scale = limit_max_side(pil, max_side=max_side)

        with torch.no_grad():
            out = model([to_tensor(pil_scaled).to(device)])[0]

        pred = model([to_tensor(pil_scaled).to(device)])[0]
        boxes  = pred.get("boxes")
        scores = pred.get("scores")
        labels = pred.get("labels")

        # подготовим рисование на ОРИГИНАЛЕ
        draw = ImageDraw.Draw(pil)
        font = None
        try:
            from PIL import ImageFont
            font = ImageFont.truetype("arial.ttf", 16)
        except Exception:
            pass

        objects = []

        if boxes is not None and len(boxes) > 0:
            boxes  = boxes.cpu()
            scores = scores.cpu()
            labels = labels.cpu()

            keep = scores >= score_thresh
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

            # вернём координаты к исходному масштабу
            if scale != 1.0 and len(boxes) > 0:
                boxes = boxes / scale

            for b, s, l in zip(boxes, scores, labels):
                x1, y1, x2, y2 = [float(v) for v in b.tolist()]
                cls_idx = int(l)
                if cls_idx < 0 or cls_idx >= len(classes):
                    continue
                cls_name = classes[cls_idx]
                if cls_name == "background":
                    continue

                # рисуем bbox и подпись (без использования textlength, чтобы не зависеть от версии Pillow)
                draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
                txt = f"{cls_name} {s.item():.2f}"
                # простая подложка фиксированного размера
                pad_w, pad_h = 4, 18
                draw.rectangle([x1, y1 - pad_h - 2, x1 + max(80, len(txt)*7) , y1], fill=(0, 255, 0))
                draw.text((x1 + 3, y1 - pad_h), txt, fill=(0, 0, 0), font=font)

                objects.append({
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "label": cls_name,
                    "score": float(s.item()),
                })

        # если ничего не осталось после порога — всё равно сохраним картинку с подписью
        if not objects:
            draw.text((10, 10), "no detections", fill=(255, 0, 0), font=font)

        # сохранить PNG и JSON
        vis_path = Path(out_dir) / f"{img_path.stem}_pred.png"
        pil.save(vis_path)

        json_path = Path(out_dir) / f"{img_path.stem}_pred.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"file": img_path.name, "objects": objects}, f, ensure_ascii=False, indent=2)

    # общий CSV
    if results_csv:
        import csv
        with open(Path(out_dir) / "predictions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "label", "score", "x1", "y1", "x2", "y2"])
            w.writerows(results_csv)
    print("Done.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", type=str, required=True, help="папка с новыми чертежами")
    ap.add_argument("--out_dir", type=str, default="runs/infer", help="куда сохранять результаты")
    ap.add_argument("--weights", type=str, default="checkpoints/best.pth")
    ap.add_argument("--config", type=str, default="config/train.yaml")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--score_thresh", type=float, default=0.05)
    ap.add_argument("--max_side", type=int, default=2000)
    args = ap.parse_args()

    infer_folder(
        images_dir=args.images_dir,
        out_dir=args.out_dir,
        weights=args.weights,
        cfg_path=args.config,
        device=args.device,
        score_thresh=args.score_thresh,
        max_side=args.max_side,
    )

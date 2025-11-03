# src/datasets.py
import os
import json
from typing import List, Dict, Any

import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFile

# безопасные настройки для больших картинок
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


class DrawingDataset(Dataset):
    """
    Dataset для Faster/Mask R-CNN под ваши COCO-файлы из CVAT.

    JSON-структура:
      images:      [{id, file_name, width, height}, ...]
      annotations: [{id, image_id, bbox:[x,y,w,h], category_id, ...}, ...]
      categories:  [{id, name}, ...]

    classes: список, где 0-й элемент — 'background',
             далее 7 ошибок в том же виде, как в categories[].name.
    """
    def __init__(
        self,
        images_dir: str,
        ann_file: str,
        classes: List[str],
        transforms=None,
        max_side: int = 2000,
    ) -> None:
        self.images_dir = images_dir
        self.max_side = int(max_side)
        self.transforms = transforms

        # читаем COCO-файл
        with open(ann_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # индекс изображений по id
        self.imgs: Dict[int, Dict[str, Any]] = {img["id"]: img for img in data["images"]}

        # индекс аннотаций по image_id
        self.annots: Dict[int, List[Dict[str, Any]]] = {}
        for ann in data.get("annotations", []):
            self.annots.setdefault(ann["image_id"], []).append(ann)

        self.ids = list(self.imgs.keys())

        # классы из конфига
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

        # маппинг COCO category_id -> индекс класса модели
        # в твоих файлах:
        #   id:1 → "broken_contour" → index 1
        #   id:2 → "short_circuit"  → index 2
        #   ...
        self.catid_to_idx: Dict[int, int] = {}
        for cat in data.get("categories", []):
            name = cat["name"]
            cid = cat["id"]
            if name not in self.class_to_idx:
                print(f"[warn] category '{name}' from {ann_file} is not in classes list, will be skipped")
                continue
            self.catid_to_idx[cid] = self.class_to_idx[name]

    def __len__(self) -> int:
        return len(self.ids)

    def _load_and_resize(self, img_path: str):
        """Открыть картинку и при необходимости уменьшить до max_side."""
        img = Image.open(img_path)
        w0, h0 = img.size
        scale = 1.0
        m = max(w0, h0)
        if self.max_side and m > self.max_side:
            scale = self.max_side / float(m)
            new_w = int(round(w0 * scale))
            new_h = int(round(h0 * scale))
            img = img.resize((new_w, new_h), Image.BILINEAR)
        img = img.convert("RGB")
        return img, scale

    def __getitem__(self, idx: int):
        img_id = self.ids[idx]
        info = self.imgs[img_id]

        rel_path = str(info["file_name"]).lstrip("/\\")
        img_path = os.path.join(self.images_dir, rel_path)

        # 1) картинка + масштаб
        img, scale = self._load_and_resize(img_path)
        w, h = img.size

        # 2) аннотации
        anns = self.annots.get(img_id, [])
        boxes_list = []
        labels_list = []

        for obj in anns:
            cid = obj.get("category_id")
            if cid is None:
                continue
            cls_idx = self.catid_to_idx.get(cid)
            if cls_idx is None:
                # категория не описана в classes -> игнорируем
                continue

            x, y, bw, bh = obj["bbox"]  # COCO: [x,y,w,h]

            # масштабируем под уменьшенное изображение
            if scale != 1.0:
                x *= scale
                y *= scale
                bw *= scale
                bh *= scale

            x1, y1 = x, y
            x2, y2 = x + bw, y + bh

            # клип по границам
            x1 = max(0.0, min(float(x1), w - 1))
            y1 = max(0.0, min(float(y1), h - 1))
            x2 = max(0.0, min(float(x2), w - 1))
            y2 = max(0.0, min(float(y2), h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes_list.append([x1, y1, x2, y2])
            labels_list.append(cls_idx)

        if boxes_list:
            boxes = torch.tensor(boxes_list, dtype=torch.float32)   # [N, 4]
            labels = torch.tensor(labels_list, dtype=torch.int64)   # [N]
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor(img_id, dtype=torch.int64),
            "area": areas,
            "iscrowd": torch.zeros((labels.shape[0],), dtype=torch.int64),
        }

        # 3) transforms: тут только ToTensor/нормализация/цвет — НИЧЕГО геометрического
        if self.transforms is not None:
            img = self.transforms(img)

        return img, target

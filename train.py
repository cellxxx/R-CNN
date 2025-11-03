import os
import time
import yaml
import torch
from torch.utils.data import DataLoader

from src.datasets import DrawingDataset
from src.utils import get_transform, collate_fn
from src.models import get_detection_model

# для mAP по COCO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from PIL import Image
from torchvision.transforms.functional import to_tensor


@torch.no_grad()
def evaluate_coco_map(model, ann_file, img_dir, class_names, device, score_thresh=0.001):
    coco_gt = COCO(ann_file)
    img_ids = coco_gt.getImgIds()
    id2im = {im["id"]: im for im in coco_gt.loadImgs(img_ids)}
    cat_name2id = {c["name"]: c["id"] for c in coco_gt.loadCats(coco_gt.getCatIds())}

    model.eval()
    results = []

    for img_id in img_ids:
        info = id2im[img_id]
        path = os.path.join(img_dir, info["file_name"])
        img = Image.open(path).convert("RGB")

        pred = model([to_tensor(img).to(device)])[0]
        boxes  = pred.get("boxes")
        scores = pred.get("scores")
        labels = pred.get("labels")
        if boxes is None or scores is None or labels is None or len(boxes) == 0:
            continue

        boxes  = boxes.detach().cpu().numpy()
        scores = scores.detach().cpu().numpy()
        labels = labels.detach().cpu().numpy()

        for b, s, l in zip(boxes, scores, labels):
            if s < score_thresh:
                continue
            # защита от выхода индекса за границы имен классов
            l = int(l)
            if l < 0 or l >= len(class_names):
                continue
            cls_name = class_names[l]
            if cls_name == "background":
                continue

            x1, y1, x2, y2 = [float(x) for x in b.tolist()]
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue

            cat_id = cat_name2id.get(cls_name)
            if cat_id is None:
                continue

            results.append({
                "image_id": img_id,
                "category_id": int(cat_id),
                "bbox": [x1, y1, w, h],
                "score": float(s),
            })

    # ВАЖНО: если детектов нет — возвращаем нули и выходим без COCOeval
    if not results:
        print("   (no detections on val — mAP set to 0.0)")
        return 0.0, 0.0

    coco_dt = coco_gt.loadRes(results)
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    map_50_95 = float(evaluator.stats[0])  # mAP@[.50:.95]
    map_50    = float(evaluator.stats[1])  # mAP@50
    return map_50_95, map_50



def main():
    cfg = yaml.safe_load(open("config/train.yaml", "r", encoding="utf-8"))
    device = torch.device(cfg["train"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Проверим epochs
    epochs = int(cfg["train"].get("epochs", 25))
    if epochs < 1:
        print("[warn] cfg.train.epochs < 1 — принудительно ставлю 1")
        epochs = 1
    print(f"Planned epochs: {epochs}")

    # ============ датасеты (позиционные аргументы) ============
    classes = cfg["model"]["error_classes"]  # ['background', 'broken_contour', ...]
    ds_train = DrawingDataset(
        cfg["dataset"]["train_images"],
        cfg["dataset"]["train_anns"],
        classes,
        transforms=get_transform(train=True)
    )
    ds_val = DrawingDataset(
        cfg["dataset"]["val_images"],
        cfg["dataset"]["val_anns"],
        classes,
        transforms=get_transform(train=False)
    )
    print(f"Train images: {len(ds_train)} | Val images: {len(ds_val)}")

    # ============ DataLoader'ы ============
    # На Windows/CPU держим num_workers=0
    loader_train = DataLoader(
        ds_train,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        collate_fn=collate_fn
    )
    loader_val = DataLoader(
        ds_val,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        collate_fn=collate_fn
    )

    # Быстрый sanity-check: возьмём одну мини-батчу до старта цикла
    try:
        _sanity = next(iter(loader_train))
        print("DataLoader sanity-check: 1 batch fetched ok.")
    except Exception as e:
        print("[fatal] DataLoader failed to yield a batch:", repr(e))
        return

    # ============ модель ============
    print("Building model...")
    model = get_detection_model(
        num_classes=cfg["model"]["num_classes"],
        pretrained=cfg["model"]["pretrained"],
        model_type=cfg["model"]["model_type"]
    ).to(device)
    print("Model ready.")

    # ============ оптимизатор/шедулер ============
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=cfg["train"]["lr"],
        momentum=0.9,
        weight_decay=0.0005
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # ============ цикл обучения ============
    best_val = float("inf")
    os.makedirs(cfg["train"]["output_dir"], exist_ok=True)

    print("Starting training loop...")
    for epoch in range(1, epochs + 1):
        # ----- TRAIN -----
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for i, (imgs, targets) in enumerate(loader_train, start=1):
            imgs = [img.to(device) for img in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(imgs, targets)  # dict of losses (train mode)
            loss = sum(loss for loss in loss_dict.values())

            if not torch.isfinite(loss):
                warn = {k: float(v.detach().cpu()) for k, v in loss_dict.items()}
                print(f"[warn][epoch {epoch} batch {i}] non-finite loss, skip:", warn)
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()

            # немного логов прогресса
            if i % 20 == 0 or i == 1:
                print(f"  [epoch {epoch}] batch {i}/{len(loader_train)} loss={loss.item():.4f}")

        scheduler.step()
        epoch_loss /= max(1, len(loader_train))
        print(f"Epoch {epoch}/{epochs}  train_loss={epoch_loss:.4f}  time={time.time()-t0:.1f}s")

        # ----- VAL LOSS -----
        # Для val_loss считаем лоссы в train() под no_grad (веса не меняются).
        val_loss = 0.0
        model.train()
        with torch.no_grad():
            for imgs, targets in loader_val:
                imgs = [img.to(device) for img in imgs]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss_dict = model(imgs, targets)
                val_loss += float(sum(loss for loss in loss_dict.values()).item())
        val_loss /= max(1, len(loader_val))
        print(f" → val_loss={val_loss:.4f}")

        # ----- COCO mAP на val -----
        map_50_95, map_50 = evaluate_coco_map(
            model=model,
            ann_file=cfg["dataset"]["val_anns"],
            img_dir=cfg["dataset"]["val_images"],
            class_names=classes,
            device=device,
            score_thresh=0.001,
        )
        print(f" → mAP@[.50:.95]={map_50_95:.3f} | mAP@50={map_50:.3f}")

        # ----- SAVE -----
        model.eval()
        ckpt = os.path.join(cfg["train"]["output_dir"], f"epoch{epoch}.pth")
        torch.save(model.state_dict(), ckpt)
        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(cfg["train"]["output_dir"], "best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"   ✓ saved best to {best_path}")

    print("Training complete.")


if __name__ == "__main__":
    main()

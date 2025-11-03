import yaml, torch
cfg = yaml.safe_load(open("config/train.yaml", 'r', encoding='utf-8'))
print("Config:", cfg['model'])
print("Torch:", torch.__version__)

print("CFG classes:", cfg["model"]["error_classes"])

# Показать имена из COCO categories вал-набора
import json
with open(cfg["dataset"]["val_anns"], "r", encoding="utf-8") as f:
    coco_val = json.load(f)
cats = [c["name"] for c in coco_val.get("categories", [])]
print("VAL categories:", cats)

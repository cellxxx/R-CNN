# src/models.py
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

def get_detection_model(num_classes: int,
                        pretrained: bool = True,
                        model_type: str = "fasterrcnn"):
    """
    Фабрика моделей:
      model_type = 'fasterrcnn' или 'maskrcnn'
    num_classes = фон + число ошибок
    """
    if model_type == "fasterrcnn":
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            pretrained=pretrained
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return model

    elif model_type == "maskrcnn":
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            pretrained=pretrained
        )
        # box head
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        # mask head
        in_mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
        hidden_dim = 256
        model.roi_heads.mask_predictor = MaskRCNNPredictor(
            in_mask_features, hidden_dim, num_classes
        )
        return model

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

import json
import os
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from smqtk_image_io.bbox import AxisAlignedBoundingBox
from smqtk_detection.impls.detect_image_objects.centernet import CenterNetVisdrone

data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)

model_file = os.path.join(data_dir, "checkpoint/best.pth")

center_net_detector = CenterNetVisdrone(
    arch="resnet50",
    model_file="data/centernet-resnet50.pth",
    max_dets=500,
    use_cuda=False,
    batch_size=1,
    num_workers=1,
)

dets = list(list(center_net_detector([img]))[0])
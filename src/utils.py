# src/utils.py
from torchvision import transforms

def get_transform(train: bool):
    """
    Базовые преобразования: в тензор + случайный flip для train.
    """
    t_list = [transforms.ToTensor()]
    if train:
        t_list.append(transforms.RandomHorizontalFlip(0.5))
    return transforms.Compose(t_list)

def collate_fn(batch):
    """
    Склеиваем батч list of tuples → tuple of lists
    """
    return tuple(zip(*batch))

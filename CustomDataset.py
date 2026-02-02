from torch.utils.data import Dataset
from PIL import Image, UnidentifiedImageError
import numpy as np


class MyCustomDataset(Dataset):
    def __init__(
        self,
        image_paths=None,
        targets=None,
        transform=None,
        data_tensor=None,
        class_to_idx=None,
    ):
        self.transform = transform
        self.data_tensor = data_tensor
        self.class_to_idx = class_to_idx
        self.image_paths = image_paths
        self.targets = targets

    def __getitem__(self, idx):
        # CIFAR mode: directly use tensor/ndarray images
        if self.data_tensor is not None:
            img = self.data_tensor[idx]
            if isinstance(img, np.ndarray):  # CIFAR: convert numpy → PIL
                img = Image.fromarray(img)
            if self.transform:
                img = self.transform(img)
            return img, self.targets[idx]

        # ImageNet mode: images loaded from disk path
        else:
            path = self.image_paths[idx]
            try:
                img = Image.open(path).convert("RGB")
                if self.transform:
                    img = self.transform(img)
                return img, self.targets[idx]
            except (OSError, UnidentifiedImageError) as e:
                print(f"⚠️ Skipping unreadable image: {path} → {e}")
                return self.__getitem__((idx + 1) % len(self))

    def __len__(self):
        return len(self.targets)

import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import random

class MRADataset(Dataset):
    def __init__(self, images_dir, labels_dir, augment=False):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_files = sorted(list(self.images_dir.glob("*.npy")))
        self.augment = augment

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        lbl_path = self.labels_dir / img_path.name

        # Load numpy arrays
        image = np.load(img_path)
        mask = np.load(lbl_path)

        # Basic augmentation
        if self.augment and random.random() > 0.5:
            # Horizontal flip
            image = np.copy(np.fliplr(image))
            mask = np.copy(np.fliplr(mask))
            
        if self.augment and random.random() > 0.5:
            # Vertical flip
            image = np.copy(np.flipud(image))
            mask = np.copy(np.flipud(mask))

        # Convert to PyTorch tensors (C, H, W)
        image = torch.from_numpy(image.copy()).unsqueeze(0).float()
        mask = torch.from_numpy(mask.copy()).unsqueeze(0).float()

        return image, mask


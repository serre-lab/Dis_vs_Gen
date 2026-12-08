import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets


class ImageNetTrainDataset(datasets.ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root=root, transform=transform)


class ImageNetValDataset(Dataset):
    def __init__(self, val_dir, val_map_path, transform=None):
        self.val_dir = val_dir
        self.transform = transform
        self.samples = []

        with open(val_map_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 2:
                    continue
                fname, label = parts
                self.samples.append((fname, int(label)))

        if len(self.samples) == 0:
            raise ValueError(f"No validation samples found in {val_map_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname, label = self.samples[idx]
        img_path = os.path.join(self.val_dir, fname)

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Missing validation image: {img_path}")

        img = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img, label

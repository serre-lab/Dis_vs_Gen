import os

import numpy as np
import pandas as pd
import torch
from skimage import io, transform as sk_transform
from torch.utils.data import Dataset


class GlossDataset(Dataset):
    """Rendered gloss images with binary gloss labels.

    `data_dir` must contain the images (rgb_<scene_num>.png) and
    image_information.csv, which has one row per image with at least the
    columns `scene_num` and `gloss_cat`.
    """

    def __init__(self, data_dir, indices=None, transform=None, csv_name="image_information.csv"):
        self.data_dir = data_dir
        self.transform = transform
        self.csv_path = os.path.join(data_dir, csv_name)

        # Load labels and image paths
        self.img_paths, self.labels = self._load_labels()

        # Use all indices if none are provided
        if indices is not None:
            self.indices = np.array(indices)
        else:
            self.indices = np.arange(len(self.img_paths))

        self.selected_labels = self.labels[self.indices]

        # Preload the selected images
        self.images = self._load_images(self.indices)
        print("labels, images:", len(self.selected_labels), len(self.images))

    def _load_images(self, indices):
        images = []
        selected_paths = [self.img_paths[i] for i in indices]
        for img_path in selected_paths:
            image_full_path = os.path.join(self.data_dir, img_path)
            if not os.path.exists(image_full_path):
                continue  # Skip if the image file does not exist
            try:
                image = io.imread(image_full_path)
                # Ensure image has 3 channels
                if image.ndim == 2:
                    image = np.stack([image] * 3, axis=-1)
                elif image.shape[2] > 3:
                    image = image[:, :, :3]
                image = sk_transform.resize(image, (128, 128, 3))
                image = np.clip(255 * image, 0, 255).astype(np.uint8)
                images.append(image)
            except Exception as e:
                print(f"Error processing {image_full_path}: {e}")
        return images

    def _load_labels(self):
        image_info = pd.read_csv(self.csv_path)
        image_info['scene_num'] = image_info['scene_num'].apply(lambda x: f"rgb_{x}.png")
        img_paths = list(image_info['scene_num'])
        gloss_labels = np.array(image_info['gloss_cat']).astype('int')
        return img_paths, gloss_labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.selected_labels[idx]

        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image.transpose((2, 0, 1))).float() / 255.0

        return image, label

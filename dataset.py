import torch.nn.functional as F
from PIL import Image
import numpy as np
from os.path import join
from torch.utils.data import Dataset, DataLoader
import os
from torchvision import transforms as T
from collections import defaultdict
from typing import Callable


# dataset class
class Dataset(Dataset):

    def __init__(
        self, images: list[np.ndarray], labels: list[int], transform: Callable
    ):
        self.images = images
        self.labels = labels

        self.transform = transform

    def __getitem__(self, idx):
        x = self.images[idx]
        y = self.labels[idx]

        return self.transform(Image.fromarray(x)), y

    def __len__(self):
        return len(self.images)


def create_ttf(input_dim: int):

    train_ttf = T.Compose(
        [
            T.Resize(size=(input_dim, input_dim)),
            T.RandomHorizontalFlip(),  # Randomly flip horizontally
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    test_ttf = T.Compose(
        [
            T.Resize(size=(input_dim, input_dim)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    return train_ttf, test_ttf


# load dataset in memory
def load_dataset_folder(
    db_folder: str, batch_size: int = 32, input_dim: int = 56
) -> tuple[np.ndarray, np.ndarray]:

    db = defaultdict(list)
    for name in os.listdir(db_folder):

        prefix = os.path.join(db_folder, name)
        if not os.path.isdir(prefix):
            continue

        for img_file in os.listdir(prefix):

            # only cropped images are use for training
            if "_cropped" not in img_file:
                continue

            # image
            x = Image.open(join(prefix, img_file))
            db[name].append(np.array(x))

    # let remove classes with  less than 3 images
    keys = list(db.keys())
    for k in keys:
        if len(db[k]) < 3:
            db.pop(k)

    no_classes = len(db)
    no_images = sum(len(o) for o in db.values())
    print(f"No. of classes: {no_classes}")
    print(f"No. of Images : {no_images}")

    # let use the 10% for validation, keeping at least one image per class in the traing dataset
    name2label = {name: i for i, name in enumerate(db.keys())}
    nval = int(0.1 * no_images)
    keys = list(db.keys())

    val_images = []
    val_labels = []
    for _ in range(no_images):
        selected_name = str(np.random.choice(keys, 1)[0])
        selected_label = name2label[selected_name]

        images = db[selected_name]
        if len(images) > 1:
            val_images.append(images.pop())
            val_labels.append(selected_label)
            nval -= 1

        if nval <= 0:
            break

    # the rest of for training
    train_images = []
    train_labels = []
    for name, images in db.items():
        n = len(images)
        label = name2label[name]

        train_images.extend(images)
        train_labels.extend([label] * n)

    # transforms
    train_ttf, test_ttf = create_ttf(input_dim=input_dim)

    # train dataset and loader
    train_dataset = Dataset(train_images, train_labels, train_ttf)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )

    # val dataset and loader
    val_dataset = Dataset(val_images, val_labels, test_ttf)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )

    return train_loader, val_loader, no_classes

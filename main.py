import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import os

label_map = {
    "light": 0,
    "medium": 1,
    "heavy": 2
}

class InkDataset(Dataset):
    def __init__(self, csv_path, image_dir):
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # image
        img_path = os.path.join(self.image_dir, row["file_name"])
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        # numeric inputs
        numeric = torch.tensor([
            row["cyan"],
            row["magenta"],
            row["yellow"],
            row["black"],
            row["coverage"],
            row["whitespace"]
        ], dtype=torch.float32)

        # label
        label = torch.tensor(label_map[row["ink_level"]], dtype=torch.long)

        return image, numeric, label

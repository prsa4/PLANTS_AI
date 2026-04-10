import os 
import torch 
import cv2
from torch.utils.data import Dataset, DataLoader 
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np

class LeafDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images=sorted(os.listdir(image_dir))
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self,index):
        item = self.images[index]
        img, mask = os.path.join(self.image_dir, item), os.path.join(self.mask_dir, os.path.splitext(item)[0] + ".png")
        
        image = Image.open(img).convert("RGB")
        image = np.array(image)

        mask = Image.open(mask).convert("L")
        mask=np.array(mask)

        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image = aug["image"]
            mask = aug["mask"]

        mask = (mask > 0.4).float()

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        return image, mask


transfrm = A.Compose([
    A.Resize(256,256),
    A.VerticalFlip(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=30, p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussianBlur(p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

data_path_img = "datasets/unet/images"
data_path_mask = "datasets/unet/masks"
dataset = LeafDataset(data_path_img,data_path_mask,transfrm)

DataLoad = DataLoader(
    dataset=dataset,
    batch_size=8,
    shuffle=True,
    pin_memory=True,
    num_workers=2
)


if __name__ == "__main__":
    for images, masks in DataLoad:
        print("img:", images.shape)
        print("mask", masks.shape) 

        print("kolvo mask:", masks.min().item(), masks.max().item())
        break
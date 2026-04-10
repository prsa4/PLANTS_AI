import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader

from data import LeafDataset, transfrm
from model.unet import UNet


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

dataset = LeafDataset(
    "datasets/unet/images",
    "datasets/unet/masks",
    transform=transfrm
)

loader = DataLoader(dataset, batch_size=8, shuffle=True)


model = UNet().to(DEVICE)


bce = nn.BCEWithLogitsLoss()

def dice_loss(pred, target):
    pred = torch.sigmoid(pred)
    smooth = 1e-7
    intersection = (pred * target).sum()
    return 1 - (2 * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def loss_fn(pred, target):
    return bce(pred, target) + dice_loss(pred, target)


optimizer = optim.Adam(model.parameters(), lr=1e-3)


EPOCHS = 30

for epoch in range(EPOCHS):
    model.train()
    loop = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for images, masks in loop:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        preds = model(images)
        loss = loss_fn(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loop.set_postfix(loss=loss.item())


torch.save(model.state_dict(), "models/unet_model.pth")

print("SAVED")

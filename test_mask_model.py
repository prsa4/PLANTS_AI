import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

from model.unet import UNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = UNet().to(DEVICE)
model.load_state_dict(torch.load("models/unet_model.pth"))
model.eval()


transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])


img_path = "test.jpg" 

image = Image.open(img_path).convert("RGB")
orig = np.array(image)

x = transform(image).unsqueeze(0).to(DEVICE)


with torch.no_grad():
    pred = model(x)
    pred = torch.sigmoid(pred)
    mask = (pred > 0.5).float()


mask = mask.squeeze().cpu().numpy()


mask = (mask * 255).astype("uint8")

import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(orig)

plt.subplot(1,2,2)
plt.title("Mask")
plt.imshow(mask, cmap="gray")

plt.show()
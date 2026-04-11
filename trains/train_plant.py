import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split

MODEL_PATH = "models/plant_model.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(
    root="datasets/plant_dataset/",
    transform=transform
)

train_len = int(0.8 * len(dataset))
val_len = len(dataset) - train_len
data_train, data_val = random_split(dataset, [train_len, val_len])

train_loader = DataLoader(
    data_train,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    data_val,
    batch_size=32,
    shuffle=False
)

model = models.efficientnet_v2_s(pretrained=True)

for param in model.parameters():
    param.requires_grad = True

num_classes = len(dataset.classes)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

for param in model.classifier.parameters():
    param.requires_grad = True

model = model.to(DEVICE)

os.makedirs("models", exist_ok=True)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=1e-5)

EPOCHS = 5
best_acc = 0.0

for epoch in range(EPOCHS):
    # ===== TRAIN =====
    model.train()
    total_loss = 0.0

    for imgs, labels in train_loader:
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        pred = model(imgs)
        loss = criterion(pred, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    a = 0
    b = 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)

            out = model(imgs)
            _, pred = torch.max(out, 1)

            b += labels.size(0)
            a += (pred == labels).sum().item()

    stat = a / b

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss = {total_loss:.5f} | Val acc = {stat:.3f}")


    if stat > best_acc:
        best_acc = stat
        torch.save(model.state_dict(), MODEL_PATH)


print("Done")
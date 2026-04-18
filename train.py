# ==========================
# Waste Classification (VS Code / PyTorch + GPU)
# ==========================

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm


# ==========================
# CONFIGURE DATASET PATH HERE
# ==========================
# Example:
# DATASET_DIR = r"D:\DATA\images"

DATASET_DIR = r"D:/CODE/427/Recycle/images"


# ==========================
# GPU DEVICE
# ==========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\nUsing device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA not available – running on CPU")



# ==========================
# SAFE IMAGE READER
# ==========================
def safe_load_image(path):
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            return img.size   # (width, height)
    except:
        return (None, None)


# ==========================
# DATASET SCANNING + SUMMARY
# ==========================
image_paths, categories, subfolders = [], [], []
widths, heights, file_sizes_kb = [], [], []

for root, _, files in os.walk(DATASET_DIR):
    for f in files:
        if f.lower().endswith((".png", ".jpg", ".jpeg")):

            path = os.path.join(root, f)

            # Skip MacOS ghost files
            if os.path.basename(path).startswith("._"):
                continue

            parts = os.path.normpath(path).split(os.sep)

            category  = parts[-3] if len(parts) >= 3 else "unknown"
            subfolder = parts[-2] if len(parts) >= 2 else "unknown"

            w, h = safe_load_image(path)
            size_kb = os.path.getsize(path) / 1024

            image_paths.append(path)
            categories.append(category)
            subfolders.append(subfolder)
            widths.append(w)
            heights.append(h)
            file_sizes_kb.append(size_kb)

df = pd.DataFrame({
    "path": image_paths,
    "category": categories,
    "subfolder": subfolders,
    "width": widths,
    "height": heights,
    "file_size_kb": file_sizes_kb
})

print("\nTotal images found:", len(df))
print("Classes detected:", df["category"].nunique())


# ==========================
# VISUAL STATISTICS
# ==========================
plt.figure(figsize=(8,5))
df["category"].value_counts().plot(kind="bar")
plt.title("Images per Category")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
df["subfolder"].value_counts().plot(kind="bar", color="orange")
plt.title("Images per Subfolder")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

clean_df = df.dropna(subset=["width", "height"])
plt.figure(figsize=(8,5))
plt.scatter(clean_df["width"], clean_df["height"], alpha=0.3)
plt.title("Image Width vs Height")
plt.xlabel("Width")
plt.ylabel("Height")
plt.grid()
plt.show()

plt.figure(figsize=(8,5))
plt.hist(df["file_size_kb"], bins=30)
plt.title("Image File Size Distribution (KB)")
plt.xlabel("Size (KB)")
plt.ylabel("Frequency")
plt.show()


# ==========================
# DATA TRANSFORMS
# ==========================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2, contrast=0.2, saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])


# ==========================
# LOAD DATASET
# ==========================
full_dataset = datasets.ImageFolder(
    root=DATASET_DIR,
    transform=train_transform
)

indices = list(range(len(full_dataset)))
labels = full_dataset.targets

train_idx, temp_idx = train_test_split(
    indices, test_size=0.30,
    stratify=labels, random_state=42
)

val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50,
    stratify=[labels[i] for i in temp_idx],
    random_state=42
)

train_dataset = Subset(full_dataset, train_idx)

val_dataset = Subset(
    datasets.ImageFolder(DATASET_DIR, transform=val_test_transform),
    val_idx
)

test_dataset = Subset(
    datasets.ImageFolder(DATASET_DIR, transform=val_test_transform),
    test_idx
)

BATCH_SIZE = 32

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print("\nClasses:", full_dataset.classes)
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Test samples:", len(test_dataset))


# ==========================
# TRAINING UTILITIES
# ==========================
NUM_CLASSES = len(full_dataset.classes)
EPOCHS = 10
LR = 1e-4

criterion = nn.CrossEntropyLoss()


def train_one_epoch(model, loader, optimizer):
    model.train()
    running_loss, correct, total = 0, 0, 0

    for images, labels in tqdm(loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / len(loader), correct / total


def evaluate(model, loader):
    model.eval()
    running_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / len(loader), correct / total


def evaluate_metrics(model, loader):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")

    return acc, f1_macro, f1_weighted



# ==========================
# MODEL TRAINING WRAPPER
# ==========================
def train_model(model, name):
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer)
        val_loss, val_acc = evaluate(model, val_loader)

        print(f"[{name}] Epoch {epoch+1}/{EPOCHS} "
              f"| Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    acc, f1_m, f1_w = evaluate_metrics(model, test_loader)
    print(f"\n{name} RESULTS")
    print("Accuracy:", acc)
    print("F1 Macro:", f1_m)
    print("F1 Weighted:", f1_w)

    # free VRAM before loading next model
    del model
    torch.cuda.empty_cache()



# ==========================
# TRAIN MODELS
# ==========================
if __name__ == "__main__":
    print("\n==== Training ResNet-50 ====")
    resnet50 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    resnet50.fc = nn.Linear(resnet50.fc.in_features, NUM_CLASSES)
    train_model(resnet50, "ResNet-50")

    print("\n==== Training EfficientNet-B0 ====")
    efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    efficientnet.classifier[1] = nn.Linear(efficientnet.classifier[1].in_features, NUM_CLASSES)
    train_model(efficientnet, "EfficientNet-B0")

    print("\n==== Training MobileNet-V2 ====")
    mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    mobilenet.classifier[1] = nn.Linear(mobilenet.classifier[1].in_features, NUM_CLASSES)
    train_model(mobilenet, "MobileNet-V2")

    print("\n==== Training DenseNet-121 ====")
    densenet = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    densenet.classifier = nn.Linear(densenet.classifier.in_features, NUM_CLASSES)
    train_model(densenet, "DenseNet-121")

    print("\n==== Training ViT-B/16 ====")
    vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    vit.heads.head = nn.Linear(vit.heads.head.in_features, NUM_CLASSES)
    train_model(vit, "ViT-B/16")

    print("\nTraining complete.")

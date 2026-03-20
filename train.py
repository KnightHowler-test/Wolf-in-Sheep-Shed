"""
train.py — Fine-tune EfficientNet-B4 on a real vs AI-generated dataset.

Dataset structure expected:
    data/
      train/
        real/      (real photos)
        fake/      (AI-generated images)
      val/
        real/
        fake/

Recommended datasets:
  - CIFAKE: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
  - CNNDetection: https://github.com/peterwang512/CNNDetection
  - GenImage:  https://github.com/GenImage-Dataset/GenImage
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from tqdm import tqdm
# ─── Config ───────────────────────────────────────────────────────────────────

DATA_DIR   = "data"
MODEL_OUT  = "models/detector.pth"
EPOCHS     = 10
BATCH_SIZE = 32
LR         = 3e-4
IMG_SIZE   = 224
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Transforms ───────────────────────────────────────────────────────────────

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=.1, contrast=.1, saturation=.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ─── Dataset + Loader ─────────────────────────────────────────────────────────

def get_loaders():
    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf)
    val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"),   transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"Classes: {train_ds.classes}")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    return train_loader, val_loader

# ─── Model ────────────────────────────────────────────────────────────────────

def build_model():
    model = timm.create_model('efficientnet_b4', pretrained=True, num_classes=2)
    return model.to(DEVICE)

# ─── Training loop ────────────────────────────────────────────────────────────

def train():
    os.makedirs("models", exist_ok=True)
    train_loader, val_loader = get_loaders()
    model    = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # ── Train ──
        model.train()
        total_loss, correct, total = 0, 0, 0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [train]"):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds = out.argmax(1)
            correct += (preds == labels).sum().item()
            total   += imgs.size(0)

        train_acc  = correct / total * 100
        train_loss = total_loss / total

        # ── Val ──
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [val]  "):
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out   = model(imgs)
                preds = out.argmax(1)
                correct += (preds == labels).sum().item()
                total   += imgs.size(0)

        val_acc = correct / total * 100
        scheduler.step()

        print(f"  Loss: {train_loss:.4f} | Train acc: {train_acc:.1f}% | Val acc: {val_acc:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"  ✓ Saved best model → {MODEL_OUT} (val acc: {val_acc:.1f}%)")

    print(f"\nTraining complete. Best val acc: {best_val_acc:.1f}%")

if __name__ == '__main__':
    train()

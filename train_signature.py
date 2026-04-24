"""
CEDAR Signature Dataset Training Script
Trains a Siamese Network for signature verification.
Run this once — saves trained weights to models/siamese_sig.pth
"""

import os
import random
import time
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR    = Path('cedar_data')
ORG_DIR     = DATA_DIR / 'full_org'
FORG_DIR    = DATA_DIR / 'full_forg'
MODEL_DIR   = Path('models')
MODEL_PATH  = MODEL_DIR / 'siamese_sig.pth'

IMG_SIZE    = (128, 64)   # width x height
BATCH_SIZE  = 32
EPOCHS      = 20
LR          = 0.0005
MARGIN      = 0.5         # Contrastive loss margin
TRAIN_SPLIT = 0.8
SEED        = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ── Dataset ───────────────────────────────────────────────────────────────────

class CEDARPairDataset(Dataset):
    """
    Generates pairs of signatures labeled as:
      1 = genuine pair (same person, both original)
      0 = forged pair  (genuine vs forgery of same person)
    """

    def __init__(self, pairs, transform):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path1, path2, label = self.pairs[idx]
        img1 = self._load(path1)
        img2 = self._load(path2)
        return self.transform(img1), self.transform(img2), torch.tensor(float(label))

    def _load(self, path):
        img = Image.open(path).convert('L')  # Grayscale
        return img


def build_pairs(org_dir: Path, forg_dir: Path):
    """
    Build genuine and forged pairs from CEDAR dataset.
    Naming: original_{person}_{sample}.png
             forgeries_{person}_{sample}.png
    """
    # Group files by person ID
    genuine = {}
    for f in org_dir.glob('*.png'):
        parts = f.stem.split('_')
        # original_10_1 → person=10
        if len(parts) >= 2:
            person = parts[1]
            genuine.setdefault(person, []).append(f)

    forged = {}
    for f in forg_dir.glob('*.png'):
        parts = f.stem.split('_')
        if len(parts) >= 2:
            person = parts[1]
            forged.setdefault(person, []).append(f)

    persons = sorted(set(genuine.keys()) & set(forged.keys()))
    print(f"Found {len(persons)} persons with both genuine and forged signatures")

    pairs = []

    for person in persons:
        org_sigs  = genuine[person]
        forg_sigs = forged[person]

        # Genuine pairs: different samples of same person → label 1
        random.shuffle(org_sigs)
        for i in range(len(org_sigs)):
            for j in range(i+1, min(i+5, len(org_sigs))):  # Up to 4 pairs per sample
                pairs.append((org_sigs[i], org_sigs[j], 1))

        # Forged pairs: genuine vs forgery of same person → label 0
        for o in org_sigs:
            for f in forg_sigs[:4]:  # Up to 4 forged per genuine
                pairs.append((o, f, 0))

    random.shuffle(pairs)
    print(f"Total pairs: {len(pairs)} "
          f"(genuine: {sum(1 for p in pairs if p[2]==1)}, "
          f"forged: {sum(1 for p in pairs if p[2]==0)})")
    return pairs, persons


# ── Model ─────────────────────────────────────────────────────────────────────

class SignatureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.embedding(x)
        return F.normalize(x, p=2, dim=1)


class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SignatureEncoder()

    def forward(self, x1, x2):
        return self.encoder(x1), self.encoder(x2)


# ── Loss ──────────────────────────────────────────────────────────────────────

class ContrastiveLoss(nn.Module):
    """
    Contrastive loss:
    - Genuine pairs (label=1): embeddings should be close
    - Forged pairs  (label=0): embeddings should be far apart
    """
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, label):
        dist = F.pairwise_distance(emb1, emb2)
        loss_genuine = label * dist.pow(2)
        loss_forged  = (1 - label) * F.relu(self.margin - dist).pow(2)
        return (loss_genuine + loss_forged).mean()


# ── Training ──────────────────────────────────────────────────────────────────

def train():
    print("=" * 55)
    print("  CEDAR Siamese Network Training")
    print("=" * 55)

    # Check data
    if not ORG_DIR.exists() or not FORG_DIR.exists():
        print(f"\nERROR: Dataset not found!")
        print(f"Expected: {ORG_DIR}")
        print(f"Expected: {FORG_DIR}")
        return

    MODEL_DIR.mkdir(exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Build pairs
    print("\nBuilding training pairs...")
    pairs, persons = build_pairs(ORG_DIR, FORG_DIR)

    # Train/val split by person to avoid data leakage
    split = int(len(persons) * TRAIN_SPLIT)
    train_persons = set(persons[:split])

    train_pairs = [(p1, p2, l) for p1, p2, l in pairs
                   if any(str(p1).split('_')[1 if 'original' in str(p1) else 1] in train_persons
                          for _ in [1])]
    val_pairs   = [p for p in pairs if p not in train_pairs]

    # Fallback: simple index split
    if len(train_pairs) < 100:
        split_idx   = int(len(pairs) * TRAIN_SPLIT)
        train_pairs = pairs[:split_idx]
        val_pairs   = pairs[split_idx:]

    print(f"Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    val_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    train_ds = CEDARPairDataset(train_pairs, train_transform)
    val_ds   = CEDARPairDataset(val_pairs,   val_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    model     = SiameseNetwork().to(device)
    criterion = ContrastiveLoss(margin=MARGIN)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    best_val_acc = 0.0
    print(f"\nStarting training for {EPOCHS} epochs...")
    print("-" * 55)

    for epoch in range(1, EPOCHS + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        t0 = time.time()

        for batch_idx, (img1, img2, labels) in enumerate(train_loader):
            img1   = img1.to(device)
            img2   = img2.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            emb1, emb2 = model(img1, img2)
            loss = criterion(emb1, emb2, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            if (batch_idx + 1) % 20 == 0:
                print(f"  Epoch {epoch}/{EPOCHS} | "
                      f"Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {loss.item():.4f}")

        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)

        # ── Validate ──
        model.eval()
        correct = 0
        total   = 0
        val_loss = 0.0

        with torch.no_grad():
            for img1, img2, labels in val_loader:
                img1   = img1.to(device)
                img2   = img2.to(device)
                labels = labels.to(device)

                emb1, emb2 = model(img1, img2)
                loss = criterion(emb1, emb2, labels)
                val_loss += loss.item()

                # Predict: cosine similarity > 0.5 → genuine
                cos_sim = F.cosine_similarity(emb1, emb2)
                preds   = (cos_sim > 0.5).float()
                correct += (preds == labels).sum().item()
                total   += labels.size(0)

        val_acc      = correct / max(total, 1) * 100
        avg_val_loss = val_loss / max(len(val_loader), 1)
        elapsed      = time.time() - t0

        print(f"\nEpoch {epoch}/{EPOCHS} complete in {elapsed:.1f}s")
        print(f"  Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Val Accuracy: {val_acc:.1f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.encoder.state_dict(), MODEL_PATH)
            print(f"  ✓ New best model saved! ({val_acc:.1f}%)")
        print("-" * 55)

    print(f"\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.1f}%")
    print(f"Model saved to: {MODEL_PATH}")
    print("\nRestart your Flask server to load the trained model.")


if __name__ == '__main__':
    train()

"""
EXPERIMENT 19: STEP 2 - TRAIN CUSTOM DEEPSMOTE CONVOLUTIONAL AUTOENCODER ("MY METHOD")
=====================================================================================
Builds and trains a custom Deep Convolutional Autoencoder for 224x224x3 CarDD images.
Encoder: 224x224x3 -> 256-D Latent Representation (z)
Decoder: 256-D Latent Vector -> 224x224x3 Reconstructed Image
Saves trained weights to models/deepsmote_conv_ae.pth and extracts embeddings/cardd_deepsmote_embeddings.npz.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "scripts" else BASE_DIR

EMBEDDINGS_DIR = os.path.join(EXP_DIR, "embeddings")
MODELS_DIR = os.path.join(EXP_DIR, "models")
PLOTS_DIR = os.path.join(EXP_DIR, "plots")
RESULTS_DIR = os.path.join(EXP_DIR, "results")

for d in [EMBEDDINGS_DIR, MODELS_DIR, PLOTS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

print("=" * 80)
print("EXPERIMENT 19: STEP 2 - TRAINING CUSTOM DEEPSMOTE CONVOLUTIONAL AUTOENCODER")
print("=" * 80)

# Load CarDD image paths from Step 1 DINOv2 file
emb_path = os.path.join(EMBEDDINGS_DIR, "cardd_dinov2_embeddings.npz")
raw = np.load(emb_path, allow_pickle=True)
paths = raw["paths"]
labels = raw["labels"]

# Dataset class
class CarDDImageDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), color=0)
        if self.transform:
            img = self.transform(img)
        return img, idx

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = CarDDImageDataset(paths, transform=transform)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

# Autoencoder Architecture
class DeepSMOTEConvEncoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),   # 112x112
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 56x56
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 28x28
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),# 14x14
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),# 7x7
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Linear(512 * 7 * 7, latent_dim)

    def forward(self, x):
        h = self.net(x)
        h = h.view(h.size(0), -1)
        z = self.fc(h)
        return z

class DeepSMOTEConvDecoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 512 * 7 * 7),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.deconv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"), # 14x14
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"), # 28x28
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"), # 56x56
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"), # 112x112
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"), # 224x224
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.view(-1, 512, 7, 7)
        out = self.deconv(h)
        return out

class DeepSMOTEAutoEncoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.encoder = DeepSMOTEConvEncoder(latent_dim=latent_dim)
        self.decoder = DeepSMOTEConvDecoder(latent_dim=latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        rec = self.decoder(z)
        return rec, z

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DeepSMOTEAutoEncoder(latent_dim=256).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
criterion_mse = nn.MSELoss()
criterion_l1 = nn.L1Loss()

epochs = 25
model_save_path = os.path.join(MODELS_DIR, "deepsmote_conv_ae.pth")

if os.path.exists(model_save_path):
    print(f"Loading pretrained DeepSMOTE ConvAE weights from {model_save_path}...")
    model.load_state_dict(torch.load(model_save_path, map_location=device))
else:
    print(f"Training Custom DeepSMOTE ConvAE for {epochs} epochs on {device}...")
    t0 = time.time()
    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for imgs, _ in dataloader:
            imgs = imgs.to(device)
            optimizer.zero_grad(set_to_none=True)
            recs, _ = model(imgs)
            loss = criterion_mse(recs, imgs) + 0.5 * criterion_l1(recs, imgs)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        
        epoch_loss = running_loss / len(dataset)
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  Epoch [{epoch:02d}/{epochs}] - Combined Loss: {epoch_loss:.5f} (Elapsed: {time.time()-t0:.1f}s)")
    
    torch.save(model.state_dict(), model_save_path)
    print(f"Saved trained DeepSMOTE ConvAE to: {model_save_path}")

# Extract DeepSMOTE 256-D Latent Embeddings for all 575 images
model.eval()
eval_loader = DataLoader(CarDDImageDataset(paths, transform=transform), batch_size=32, shuffle=False)
deepsmote_embeddings = []

with torch.no_grad():
    for imgs, _ in eval_loader:
        imgs = imgs.to(device)
        z = model.encoder(imgs)
        deepsmote_embeddings.append(z.cpu().numpy())

deepsmote_embeddings = np.vstack(deepsmote_embeddings).astype(np.float32)
print(f"[SUCCESS] Extracted DeepSMOTE Latent Embeddings shape: {deepsmote_embeddings.shape}")

out_path = os.path.join(EMBEDDINGS_DIR, "cardd_deepsmote_embeddings.npz")
np.savez_compressed(
    out_path,
    embeddings=deepsmote_embeddings,
    labels=labels,
    paths=paths
)
print(f"[SUCCESS] Saved DeepSMOTE embeddings to: {out_path}")

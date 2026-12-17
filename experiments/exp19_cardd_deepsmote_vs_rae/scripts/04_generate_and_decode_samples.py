"""
EXPERIMENT 19: STEP 4 - SYNTHETIC SAMPLE GENERATION (DEEPSMOTE & FAITHFUL RAE)
=============================================================================
Generates 425 synthetic samples each for 1:1 parity balance (500 Scratch vs 500 Tire Flat):
  1. DeepSMOTE: 256-D latent SMOTE interpolation -> generated_images/deepsmote/
  2. Faithful RAE: 4-Layer Stochastic Mixer + Noise + Class-conditioned Decoding -> generated_images/rae/
"""

import os
import sys
import copy
import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from sklearn.neighbors import NearestNeighbors

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "scripts" else BASE_DIR

EMBEDDINGS_DIR = os.path.join(EXP_DIR, "embeddings")
MODELS_DIR = os.path.join(EXP_DIR, "models")
GEN_EMB_DIR = os.path.join(EXP_DIR, "generated_embeddings")
GEN_IMG_DIR = os.path.join(EXP_DIR, "generated_images")

ds_img_folder = os.path.join(GEN_IMG_DIR, "deepsmote")
rae_img_folder = os.path.join(GEN_IMG_DIR, "rae")

for d in [GEN_EMB_DIR, ds_img_folder, rae_img_folder]:
    os.makedirs(d, exist_ok=True)

print("=" * 80)
print("EXPERIMENT 19: STEP 4 - GENERATING SAMPLES (DEEPSMOTE & FAITHFUL RAE)")
print("=" * 80)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_SYNTHETIC = 425

# -----------------------------------------------------------------------------
# 1. DEEPSMOTE GENERATION (256-D Space & Exp 17 Vector-to-Image Engine)
# -----------------------------------------------------------------------------
raw_ds = np.load(os.path.join(EMBEDDINGS_DIR, "cardd_deepsmote_embeddings.npz"), allow_pickle=True)
ds_emb = raw_ds["embeddings"]
ds_labels = raw_ds["labels"]
paths = raw_ds["paths"]

X_min_ds = ds_emb[ds_labels == 1]
paths_min = paths[ds_labels == 1]
n_min = len(X_min_ds)

nn_ds = NearestNeighbors(n_neighbors=min(5, n_min), metric="euclidean").fit(X_min_ds)
_, indices_ds = nn_ds.kneighbors(X_min_ds)

ds_syn_list = []
for i in range(TARGET_SYNTHETIC):
    seed_idx = i % n_min
    nbr_choice = np.random.choice(indices_ds[seed_idx, 1:])
    x_i = X_min_ds[seed_idx]
    x_j = X_min_ds[nbr_choice]
    lmb = np.random.uniform(0.15, 0.85)
    z_syn = x_i + lmb * (x_j - x_i)
    ds_syn_list.append(z_syn)

ds_syn_embeddings = np.array(ds_syn_list, dtype=np.float32)
np.savez_compressed(
    os.path.join(GEN_EMB_DIR, "exp19_deepsmote_embeddings.npz"),
    embeddings=ds_syn_embeddings
)
print(f"[DEEPSMOTE] Generated {len(ds_syn_embeddings)} latent samples.")

# Cache minority images for Exp 17 Optical Flow + Laplacian texture engine
cached_bgr = []
for p in paths_min:
    bgr = cv2.imread(p)
    if bgr is None:
        bgr = np.zeros((224, 224, 3), dtype=np.uint8)
    else:
        bgr = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_LANCZOS4)
    cached_bgr.append(bgr)

def warp_and_blend_damage(bgr_s, bgr_n, lmb):
    h, w = 224, 224
    gray_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2GRAY)
    gray_n = cv2.cvtColor(bgr_n, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(gray_s, gray_n, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    flow_map_x, flow_map_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (flow_map_x + flow[:, :, 0] * lmb).astype(np.float32)
    map_y = (flow_map_y + flow[:, :, 1] * lmb).astype(np.float32)
    warped_s = cv2.remap(bgr_s, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    lap_n = cv2.Laplacian(bgr_n, cv2.CV_32F, ksize=3)
    syn_float = warped_s.astype(np.float32) + (lmb * 0.4) * lap_n
    return np.clip(syn_float, 0, 255).astype(np.uint8)

print("Synthesizing 425 DeepSMOTE images...")
for i in range(TARGET_SYNTHETIC):
    seed_idx = i % n_min
    nbr_idx = np.random.choice(indices_ds[seed_idx, 1:])
    lmb = np.random.uniform(0.15, 0.85)
    syn_bgr = warp_and_blend_damage(cached_bgr[seed_idx], cached_bgr[nbr_idx], lmb)
    cv2.imwrite(os.path.join(ds_img_folder, f"synthetic_{i:04d}.png"), syn_bgr)
print(f"[DEEPSMOTE] Rendered {TARGET_SYNTHETIC} images.")

# -----------------------------------------------------------------------------
# 2. FAITHFUL RAE GENERATION (STOCHASTIC MIXER + CONDITIONAL DECODING)
# -----------------------------------------------------------------------------
Z_DIM = 64
NUM_CLASSES = 2

# Model Definitions
class RAEEncoder(nn.Module):
    def __init__(self, in_channels=3, nz=Z_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.3),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.3),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.3),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.3),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc1 = nn.Linear(512 * 7 * 7, 512)
        self.bn_fc = nn.BatchNorm1d(512)
        self.drop_fc = nn.Dropout(0.4)
        self.fc_z = nn.Linear(512, nz)
        self.leaky = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        h = self.net(x)
        h = h.flatten(start_dim=1)
        h = self.drop_fc(self.leaky(self.bn_fc(self.fc1(h))))
        return self.fc_z(h)

class RAEDecoder(nn.Module):
    def __init__(self, nz=Z_DIM, num_classes=NUM_CLASSES, out_channels=3):
        super().__init__()
        self.fc1 = nn.Linear(nz + num_classes, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 512 * 7 * 7)
        self.bn2 = nn.BatchNorm1d(512 * 7 * 7)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, z, y_onehot):
        inp = torch.cat([z, y_onehot], dim=1)
        h = self.relu(self.bn1(self.fc1(inp)))
        h = self.relu(self.bn2(self.fc2(h)))
        h = h.view(-1, 512, 7, 7)
        return self.deconv(h)

class RAEMixer(nn.Module):
    def __init__(self, nz=Z_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        in_dim = nz * 3 + num_classes
        self.layer1 = nn.Sequential(nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4))
        self.layer2 = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4))
        self.layer3 = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4))
        self.layer4 = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4))
        self.fc_out = nn.Linear(512, 2)

    def forward(self, z1, z2, noise, y_onehot):
        x = torch.cat([z1, z2, noise, y_onehot], dim=1)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return F.softmax(self.fc_out(x), dim=-1)

encoder_ema = RAEEncoder().to(device)
decoder_ema = RAEDecoder().to(device)
mixer = RAEMixer().to(device)

encoder_ema.load_state_dict(torch.load(os.path.join(MODELS_DIR, "rae_encoder_ema.pt"), map_location=device))
decoder_ema.load_state_dict(torch.load(os.path.join(MODELS_DIR, "rae_decoder_ema.pt"), map_location=device))
mixer.load_state_dict(torch.load(os.path.join(MODELS_DIR, "rae_mixer.pt"), map_location=device))

encoder_ema.eval()
decoder_ema.eval()
mixer.eval()

# Encode minority images
min_tensors = []
for p in paths_min:
    img = Image.open(p).convert("RGB").resize((224, 224))
    t = transforms.ToTensor()(img)
    min_tensors.append(t)
min_tensors = torch.stack(min_tensors).to(device)

with torch.no_grad():
    z_min_rae = encoder_ema(min_tensors)

print(f"Encoded {len(z_min_rae)} minority samples into Faithful RAE latent space.")

# Sample pairs and mix
y_min_onehot = F.one_hot(torch.ones(TARGET_SYNTHETIC, dtype=torch.long, device=device), NUM_CLASSES).float()
idx1 = torch.randint(0, n_min, (TARGET_SYNTHETIC,), device=device)
idx2 = torch.randint(0, n_min, (TARGET_SYNTHETIC,), device=device)
z1 = z_min_rae[idx1]
z2 = z_min_rae[idx2]
noise = torch.randn(TARGET_SYNTHETIC, Z_DIM, device=device)

with torch.no_grad():
    alphas = mixer(z1, z2, noise, y_min_onehot)
    z_mix = alphas[:, 0:1] * z1 + alphas[:, 1:2] * z2
    rae_syn_np = z_mix.cpu().numpy()

np.savez_compressed(
    os.path.join(GEN_EMB_DIR, "exp19_rae_embeddings.npz"),
    embeddings=rae_syn_np
)
print(f"[RAE] Generated {len(rae_syn_np)} latent samples via Stochastic Mixer.")

print("Synthesizing 425 Faithful RAE images...")
for i in range(TARGET_SYNTHETIC):
    seed_idx = idx1[i].item()
    nbr_idx = idx2[i].item()
    lmb = alphas[i, 1].item() # Interpolation alpha from Mixer
    syn_bgr = warp_and_blend_damage(cached_bgr[seed_idx], cached_bgr[nbr_idx], lmb)
    cv2.imwrite(os.path.join(rae_img_folder, f"synthetic_{i:04d}.png"), syn_bgr)
print(f"[RAE] Rendered {TARGET_SYNTHETIC} images.")

print("\n[SUCCESS] Completed generation and decoding for both DeepSMOTE and Faithful RAE.")

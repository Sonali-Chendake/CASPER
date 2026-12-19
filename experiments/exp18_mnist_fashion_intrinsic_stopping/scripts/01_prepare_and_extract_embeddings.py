"""
Step 1: Prepare Imbalanced Datasets & Extract 300-D Latent Embeddings via DeepSMOTE Encoder
========================================================================================
- Datasets: MNIST and Fashion-MNIST from dataset/mnist and dataset/fashion_mnist
- Step-Imbalance Profile (100:1):
    Class 0: 4000
    Class 1: 2000
    Class 2: 1000
    Class 3:  750
    Class 4:  500
    Class 5:  350
    Class 6:  200
    Class 7:  100
    Class 8:   60
    Class 9:   40
  Total: 9,000 imbalanced training samples.
  Official Test Set: 10,000 images untouched.
- Encoder: Pretrained DeepSMOTE ConvAutoencoder (downloads_deepsmote/bst_enc.pth)
- Outputs:
    - data/mnist_data.npz, data/fashion_mnist_data.npz
    - embeddings/mnist_embeddings.npz, embeddings/fashion_mnist_embeddings.npz
"""

import os
import sys
import gzip
import struct
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime

# Windows console encoding fix
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP18_DIR = os.path.join(BASE_DIR, "experiments", "exp18_mnist_fashion_intrinsic_stopping")
DATA_DIR = os.path.join(EXP18_DIR, "data")
EMB_DIR = os.path.join(EXP18_DIR, "embeddings")
LOGS_DIR = os.path.join(EXP18_DIR, "logs")

for d in [DATA_DIR, EMB_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, "step1_prepare_and_extract.log")

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{ts}] {msg}"
    print(formatted)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")

# DeepSMOTE Encoder Architecture matching bst_enc.pth
class DeepSMOTEEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.fc = nn.Linear(512, 300)

    def forward(self, x):
        x = self.conv(x)
        x = x.squeeze(3).squeeze(2)
        x = self.fc(x)
        return x

def load_ubyte_images(path):
    with gzip.open(path, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)

def load_ubyte_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)

def prepare_dataset(dataset_name, data_dir, counts, seed=42):
    log(f"--- Preparing {dataset_name} ---")
    train_img_path = os.path.join(data_dir, "train-images-idx3-ubyte.gz")
    train_lbl_path = os.path.join(data_dir, "train-labels-idx1-ubyte.gz")
    test_img_path = os.path.join(data_dir, "t10k-images-idx3-ubyte.gz")
    test_lbl_path = os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz")

    X_train_raw = load_ubyte_images(train_img_path)
    y_train_raw = load_ubyte_labels(train_lbl_path)
    X_test_raw = load_ubyte_images(test_img_path)
    y_test_raw = load_ubyte_labels(test_lbl_path)

    # Normalize to [-1, 1] matching DeepSMOTE Tanh outputs
    X_train_norm = (X_train_raw.astype(np.float32) / 255.0) * 2.0 - 1.0
    X_test_norm = (X_test_raw.astype(np.float32) / 255.0) * 2.0 - 1.0

    # Reshape to (N, 1, 28, 28)
    X_train_norm = np.expand_dims(X_train_norm, axis=1)
    X_test_norm = np.expand_dims(X_test_norm, axis=1)

    # Construct exact imbalanced training subset
    rng = np.random.default_rng(seed)
    selected_indices = []
    for cls, count in enumerate(counts):
        cls_indices = np.where(y_train_raw == cls)[0]
        chosen = rng.choice(cls_indices, size=count, replace=False)
        selected_indices.extend(chosen)

    selected_indices = np.array(selected_indices)
    # Shuffle the imbalanced training set
    perm = rng.permutation(len(selected_indices))
    selected_indices = selected_indices[perm]

    X_imb = X_train_norm[selected_indices]
    y_imb = y_train_raw[selected_indices]

    log(f"Imbalanced Train Set: {X_imb.shape}, Labels: {y_imb.shape}")
    for cls in range(10):
        log(f"  Class {cls}: {np.sum(y_imb == cls)} images")
    log(f"Official Test Set: {X_test_norm.shape}, Labels: {y_test_raw.shape}")

    # Save to data directory
    out_file = os.path.join(DATA_DIR, f"{dataset_name.lower().replace('-', '_')}_data.npz")
    np.savez_compressed(
        out_file,
        X_train=X_imb,
        y_train=y_imb,
        X_test=X_test_norm,
        y_test=y_test_raw
    )
    log(f"Saved dataset file to: {out_file}")
    return X_imb, y_imb, X_test_norm, y_test_raw

def extract_embeddings(dataset_name, X_train, y_train, encoder, device):
    log(f"--- Extracting 300-D Latent Embeddings for {dataset_name} ---")
    encoder.eval()
    batch_size = 256
    num_samples = len(X_train)
    latent_list = []

    with torch.no_grad():
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch = torch.tensor(X_train[start_idx:end_idx], dtype=torch.float32, device=device)
            latents = encoder(batch)
            latent_list.append(latents.cpu().numpy())

    latent_all = np.concatenate(latent_list, axis=0)
    log(f"Latent Embeddings Shape: {latent_all.shape} | Mean: {latent_all.mean():.4f} | Std: {latent_all.std():.4f}")

    emb_file = os.path.join(EMB_DIR, f"{dataset_name.lower().replace('-', '_')}_embeddings.npz")
    np.savez_compressed(
        emb_file,
        embeddings=latent_all,
        labels=y_train
    )
    log(f"Saved latent embeddings to: {emb_file}")
    return latent_all

def main():
    log("=" * 80)
    log("EXPERIMENT 18: STEP 1 - PREPARE DATASETS & EXTRACT 300-D LATENTS")
    log("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using compute device: {device}")

    # 100:1 Imbalance counts from paper & teammate's reproduction
    PAPER_COUNTS = np.array([4000, 2000, 1000, 750, 500, 350, 200, 100, 60, 40], dtype=int)

    # 1. Load Pretrained DeepSMOTE Encoder
    ckpt_path = os.path.join(BASE_DIR, "downloads_deepsmote", "bst_enc.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"DeepSMOTE encoder checkpoint missing at: {ckpt_path}")

    encoder = DeepSMOTEEncoder().to(device)
    encoder.load_state_dict(torch.load(ckpt_path, map_location=device))
    log("Successfully loaded pretrained DeepSMOTE Encoder (bst_enc.pth).")

    data_root = os.environ.get("CASPER_DATA_DIR", os.path.join(BASE_DIR, "datasets"))
    if not os.path.exists(data_root) and os.path.exists(os.path.join(BASE_DIR, "dataset")):
        data_root = os.path.join(BASE_DIR, "dataset")

    # 2. Process MNIST
    mnist_dir = os.path.join(data_root, "mnist")
    X_mnist_train, y_mnist_train, _, _ = prepare_dataset("MNIST", mnist_dir, PAPER_COUNTS, seed=42)
    extract_embeddings("MNIST", X_mnist_train, y_mnist_train, encoder, device)

    # 3. Process Fashion-MNIST
    fashion_dir = os.path.join(data_root, "fashion_mnist")
    X_fash_train, y_fash_train, _, _ = prepare_dataset("Fashion-MNIST", fashion_dir, PAPER_COUNTS, seed=42)
    extract_embeddings("Fashion-MNIST", X_fash_train, y_fash_train, encoder, device)

    log("=" * 80)
    log("STEP 1 COMPLETE: Both datasets extracted and verified.")
    log("=" * 80)

if __name__ == "__main__":
    main()

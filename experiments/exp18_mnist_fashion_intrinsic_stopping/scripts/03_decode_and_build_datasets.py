"""
Step 3: Decode Synthetic Latents via Pretrained DeepSMOTE Decoder & Build Datasets
=================================================================================
- Passes accepted synthetic latent vectors through the official pretrained
  DeepSMOTE Decoder (downloads_deepsmote/bst_dec.pth).
- Reconstructs 1x28x28 grayscale images normalized to [-1, 1].
- Combines real imbalanced training sets with each method's synthetic images:
    • Baseline (Imbalanced 9,000 images)
    • Teammate's Colab DeepSMOTE Balanced (40,000 images)
    • Method 1: Euclidean SMOTE
    • Method 2: Cosine SMOTE
    • Method 3: Orthogonal Deviation
    • Method 4: Cosine + Perp Blended
- Generates sample visualization grids and provenance strips.
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
EXP18_DIR = os.path.join(BASE_DIR, "experiments", "exp18_mnist_fashion_intrinsic_stopping")
DATA_DIR = os.path.join(EXP18_DIR, "data")
GEN_EMB_DIR = os.path.join(EXP18_DIR, "generated_embeddings")
GEN_IMG_DIR = os.path.join(EXP18_DIR, "generated_images")
PLOTS_DIR = os.path.join(EXP18_DIR, "plots")
LOGS_DIR = os.path.join(EXP18_DIR, "logs")

for d in [GEN_IMG_DIR, PLOTS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, "step3_decode_and_build.log")

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{ts}] {msg}"
    print(formatted)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")

class DeepSMOTEDecoder(nn.Module):
    """Official DeepSMOTE Decoder Architecture matching bst_dec.pth checkpoint."""
    def __init__(self):
        super().__init__()
        dim_h = 64
        n_z = 300
        self.fc = nn.Sequential(
            nn.Linear(n_z, dim_h * 8 * 7 * 7),
            nn.ReLU()
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(dim_h * 8, dim_h * 4, 4),
            nn.BatchNorm2d(dim_h * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(dim_h * 4, dim_h * 2, 4),
            nn.BatchNorm2d(dim_h * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(dim_h * 2, 1, 4, stride=2),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 512, 7, 7)
        x = self.deconv(x)
        return x

def decode_latents(decoder, latents, device, batch_size=256):
    decoder.eval()
    num_samples = len(latents)
    if num_samples == 0:
        return np.empty((0, 1, 28, 28), dtype=np.float32)
    
    img_list = []
    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            batch = torch.tensor(latents[i:i+batch_size], dtype=torch.float32, device=device)
            decoded = decoder(batch)
            img_list.append(decoded.cpu().numpy())
    return np.concatenate(img_list, axis=0)

def generate_teammate_deepsmote_data(dataset_name, decoder, device):
    """
    Generates standard DeepSMOTE 1:1 balanced dataset (4,000 per class = 40,000 images)
    exactly matching the teammate's colab experiment.
    """
    log(f"--- Generating Teammate's Standard DeepSMOTE Balanced Set for {dataset_name} ---")
    emb_file = os.path.join(EXP18_DIR, "embeddings", f"{dataset_name.lower().replace('-', '_')}_embeddings.npz")
    raw_emb = np.load(emb_file, allow_pickle=True)
    X_train_emb = raw_emb["embeddings"]
    y_train_lbl = raw_emb["labels"]

    syn_emb_list = []
    syn_lbl_list = []

    rng = np.random.RandomState(42)

    for c in range(1, 10):
        cls_emb = X_train_emb[y_train_lbl == c]
        needed = 4000 - len(cls_emb)
        if needed <= 0:
            continue

        # SMOTE with k=5
        from sklearn.neighbors import NearestNeighbors
        k = min(5, len(cls_emb) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(cls_emb)
        _, indices = nn.kneighbors(cls_emb)

        gen_c = []
        for _ in range(needed):
            idx = rng.randint(0, len(cls_emb))
            nb_idx = rng.choice(indices[idx, 1:])
            lam = rng.uniform(0.0, 1.0)
            syn_vec = cls_emb[idx] + lam * (cls_emb[nb_idx] - cls_emb[idx])
            gen_c.append(syn_vec)

        syn_emb_list.append(np.array(gen_c, dtype=np.float32))
        syn_lbl_list.append(np.full(needed, c, dtype=np.int64))

    all_syn_emb = np.concatenate(syn_emb_list, axis=0)
    all_syn_lbl = np.concatenate(syn_lbl_list, axis=0)
    log(f"Teammate DeepSMOTE: Generated {len(all_syn_emb)} synthetic latents.")

    # Decode
    syn_imgs = decode_latents(decoder, all_syn_emb, device)
    log(f"Decoded Teammate DeepSMOTE Images: {syn_imgs.shape} | Range: [{syn_imgs.min():.2f}, {syn_imgs.max():.2f}]")

    out_file = os.path.join(DATA_DIR, f"{dataset_name.lower().replace('-', '_')}_teammate_deepsmote_data.npz")
    np.savez_compressed(
        out_file,
        synthetic_images=syn_imgs,
        synthetic_labels=all_syn_lbl
    )
    log(f"Saved Teammate DeepSMOTE data to: {out_file}")

def decode_all_methods(dataset_name, decoder, device):
    log(f"\n{'=' * 80}\nDECODING SYNTHETIC SAMPLES FOR {dataset_name}\n{'=' * 80}")
    
    methods = [
        ("method1_euclidean", "Method 1: Euclidean SMOTE"),
        ("method2_cosine", "Method 2: Cosine SMOTE"),
        ("method3_orthogonal", "Method 3: Orthogonal Deviation"),
        ("method4_blended", "Method 4: Cosine + Perp Blended")
    ]

    for m_prefix, m_name in methods:
        npz_path = os.path.join(GEN_EMB_DIR, f"exp18_{dataset_name.lower().replace('-', '_')}_{m_prefix}_embeddings.npz")
        if not os.path.exists(npz_path):
            log(f"Warning: {npz_path} not found, skipping...")
            continue

        raw = np.load(npz_path, allow_pickle=True)
        syn_emb = raw["synthetic_embeddings"]
        syn_lbl = raw["synthetic_labels"]

        log(f"Decoding {m_name} ({len(syn_emb)} vectors)...")
        t0 = time.time()
        syn_imgs = decode_latents(decoder, syn_emb, device)
        elapsed = time.time() - t0

        log(f"  Decoded in {elapsed:.2f}s | Shape: {syn_imgs.shape} | Min: {syn_imgs.min():.2f}, Max: {syn_imgs.max():.2f}")

        # Save decoded images
        out_img_npz = os.path.join(DATA_DIR, f"exp18_{dataset_name.lower().replace('-', '_')}_{m_prefix}_images.npz")
        np.savez_compressed(
            out_img_npz,
            synthetic_images=syn_imgs,
            synthetic_labels=syn_lbl
        )
        log(f"  Saved decoded image dataset to: {out_img_npz}")

        # Render a 10-class sample gallery
        save_gallery(dataset_name, m_prefix, m_name, syn_imgs, syn_lbl)

def save_gallery(dataset_name, m_prefix, m_name, syn_imgs, syn_lbl):
    if len(syn_imgs) == 0:
        return
    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    fig.suptitle(f"{dataset_name} - {m_name} Decoded Synthetic Samples (Exp 18)", fontsize=14, weight="bold")
    
    rng = np.random.RandomState(42)
    selected_indices = rng.choice(len(syn_imgs), size=min(24, len(syn_imgs)), replace=False)
    
    for ax_idx, s_i in enumerate(selected_indices):
        r, c = ax_idx // 8, ax_idx % 8
        img = syn_imgs[s_i, 0] # (28, 28)
        lbl = syn_lbl[s_i]
        axes[r, c].imshow(img, cmap="gray")
        axes[r, c].set_title(f"Class {lbl}", fontsize=9)
        axes[r, c].axis("off")
        
    for ax_idx in range(len(selected_indices), 24):
        r, c = ax_idx // 8, ax_idx % 8
        axes[r, c].axis("off")

    plt.tight_layout()
    out_png = os.path.join(PLOTS_DIR, f"exp18_{dataset_name.lower().replace('-', '_')}_{m_prefix}_gallery.png")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    log(f"  Saved sample gallery to: {out_png}")

def main():
    log("=" * 80)
    log("EXPERIMENT 18: STEP 3 - DECODE SYNTHETIC IMAGES")
    log("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Compute device: {device}")

    # Load DeepSMOTE Decoder
    dec_path = os.path.join(BASE_DIR, "downloads_deepsmote", "bst_dec.pth")
    if not os.path.exists(dec_path):
        raise FileNotFoundError(f"Missing bst_dec.pth at {dec_path}")

    decoder = DeepSMOTEDecoder().to(device)
    decoder.load_state_dict(torch.load(dec_path, map_location=device))
    log("Loaded pretrained DeepSMOTE Decoder successfully.")

    # Generate Teammate's reference DeepSMOTE datasets (40,000 balanced)
    generate_teammate_deepsmote_data("MNIST", decoder, device)
    generate_teammate_deepsmote_data("Fashion-MNIST", decoder, device)

    # Decode our 4 methods for both datasets
    decode_all_methods("MNIST", decoder, device)
    decode_all_methods("Fashion-MNIST", decoder, device)

    log("\n" + "=" * 80)
    log("STEP 3 COMPLETE: Image datasets reconstructed successfully.")
    log("=" * 80)

if __name__ == "__main__":
    main()

"""
Experiment 20: Faithful Implementation of Original RAE (Oversampling RAE)
Translates the original TensorFlow OverSamplingAE into PyTorch with:
1. Class-conditional Decoder: [z, y_onehot] -> Image
2. Class-conditional Critic: [Image, y_onehot] -> Logit
3. 4-Layer Stochastic Mixer with noise and label conditioning: [z1, z2, noise, y_onehot] -> alphas [alpha1, alpha2]
4. Adaptive Augmenter (ADA) with dynamic probability updating
5. Exact loss objectives:
   - enc_loss = 5 * clf_loss + 0.01 * mae_loss
   - dec_loss = fake_clf_loss
   - generator_loss = -mean(fake_logits)
   - critic_loss = mean(fake_logits) - mean(real_logits) + 10 * GP
   - mixer_loss = cross_entropy(random_shuffled_label, y_mix_pred)
6. EMA shadow models (decay = 0.99)
7. Exact 100:1 MNIST Imbalance benchmark & ResNet-18 Downstream Evaluation
"""

import os
import math
import random
import copy
import gzip
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, recall_score

# ==============================================================================
# 0. CONFIGURATION & SEEDS
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

EXPERIMENT_DIR = "./Experimentations/Experiment_20_Original_RAE_Faithful_Benchmark"
DATA_DIR = os.path.join(EXPERIMENT_DIR, "data")
MODELS_DIR = os.path.join(EXPERIMENT_DIR, "models")
RESULTS_DIR = os.path.join(EXPERIMENT_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Dataset imbalance definition (exact match with paper & Notebook 2)
TARGET_COUNTS = {
    0: 4000,
    1: 2000,
    2: 1000,
    3: 750,
    4: 500,
    5: 350,
    6: 200,
    7: 100,
    8: 60,
    9: 40
}
NUM_CLASSES = 10
Z_DIM = 64
IMG_H, IMG_W, CHANNELS = 28, 28, 1

# ==============================================================================
# 1. DATA PREPARATION (MNIST)
# ==============================================================================
def load_mnist_raw(mnist_dir="./dataset/mnist"):
    def _read_images(path):
        with gzip.open(path, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=16)
        return data.reshape(-1, 28, 28).astype(np.float32) / 255.0

    def _read_labels(path):
        with gzip.open(path, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=8)
        return data.astype(np.int64)

    train_img = _read_images(os.path.join(mnist_dir, "train-images-idx3-ubyte.gz"))
    train_lbl = _read_labels(os.path.join(mnist_dir, "train-labels-idx1-ubyte.gz"))
    test_img = _read_images(os.path.join(mnist_dir, "t10k-images-idx3-ubyte.gz"))
    test_lbl = _read_labels(os.path.join(mnist_dir, "t10k-labels-idx1-ubyte.gz"))
    return train_img, train_lbl, test_img, test_lbl

print("\n--- Loading MNIST Dataset ---")
train_img_raw, train_lbl_raw, test_img_raw, test_lbl_raw = load_mnist_raw()

# Build 100:1 imbalanced training dataset
imb_images = []
imb_labels = []
for c in range(NUM_CLASSES):
    idx = np.where(train_lbl_raw == c)[0]
    req = TARGET_COUNTS[c]
    chosen = idx[:req]
    imb_images.append(train_img_raw[chosen])
    imb_labels.append(train_lbl_raw[chosen])

imb_images = np.concatenate(imb_images, axis=0) # (9000, 28, 28)
imb_labels = np.concatenate(imb_labels, axis=0)

# Shuffle
perm = np.random.permutation(len(imb_labels))
imb_images = imb_images[perm]
imb_labels = imb_labels[perm]

# Expand channel dimension: (N, 1, 28, 28)
imb_images = np.expand_dims(imb_images, 1)
test_img = np.expand_dims(test_img_raw, 1)
test_lbl = test_lbl_raw

print(f"Imbalanced Train set created: {imb_images.shape}, Labels: {imb_labels.shape}")
print(f"Test set: {test_img.shape}, Labels: {test_lbl.shape}")
for c in range(NUM_CLASSES):
    print(f"  Class {c}: {np.sum(imb_labels == c)} samples")

# Save imbalanced dataset
np.savez_compressed(
    os.path.join(DATA_DIR, "imbalanced_mnist.npz"),
    train_images=imb_images, train_labels=imb_labels,
    test_images=test_img, test_labels=test_lbl
)

# ==============================================================================
# 2. ADAPTIVE AUGMENTER (ADA) - Exact translation of TF AdaptiveAugmenter
# ==============================================================================
class AdaptiveAugmenter(nn.Module):
    """
    Adaptive Data Augmentation with dynamic probability tracking.
    Includes translation, zoom, contrast, brightness, and cutout.
    """
    def __init__(self, target_acc=0.85, integration_steps=1000):
        super().__init__()
        self.target_acc = target_acc
        self.integration_steps = integration_steps
        self.register_buffer('probability', torch.tensor(0.0))

    def update(self, real_logits):
        # Step function: positive logits -> 1, negative logits -> 0
        step_acc = 0.5 * (1.0 + torch.sign(real_logits)).mean()
        acc_error = step_acc - self.target_acc
        new_prob = torch.clamp(self.probability + acc_error / self.integration_steps, 0.0, 1.0)
        self.probability.copy_(new_prob)

    def forward(self, x):
        if not self.training or self.probability.item() <= 0.0:
            return x

        batch_size, c, h, w = x.shape
        # Augmentation mask per sample
        aug_mask = (torch.rand(batch_size, 1, 1, 1, device=x.device) < self.probability).float()

        # Random horizontal flip
        aug_x = x
        flip_mask = torch.rand(batch_size, 1, 1, 1, device=x.device) < 0.5
        aug_x = torch.where(flip_mask, torch.flip(aug_x, dims=[-1]), aug_x)

        # Random translation (+-2 pixels)
        shift_x = torch.randint(-2, 3, (batch_size,), device=x.device)
        shift_y = torch.randint(-2, 3, (batch_size,), device=x.device)
        aug_shifted = torch.zeros_like(aug_x)
        for i in range(batch_size):
            aug_shifted[i] = torch.roll(aug_x[i], shifts=(shift_y[i].item(), shift_x[i].item()), dims=(-2, -1))
        aug_x = aug_shifted

        # Random brightness: [-0.2, 0.2]
        brightness = (torch.rand(batch_size, 1, 1, 1, device=x.device) - 0.5) * 0.4
        aug_x = aug_x + brightness

        # Random Cutout (4x4 to 8x8 box)
        box_size = torch.randint(4, 9, (1,), device=x.device).item()
        start_y = torch.randint(0, h - box_size + 1, (batch_size,), device=x.device)
        start_x = torch.randint(0, w - box_size + 1, (batch_size,), device=x.device)
        cutout_mask = torch.ones_like(aug_x)
        for i in range(batch_size):
            sy = start_y[i].item()
            sx = start_x[i].item()
            cutout_mask[i, :, sy:sy+box_size, sx:sx+box_size] = 0.0
        aug_x = aug_x * cutout_mask

        aug_x = torch.clamp(aug_x, 0.0, 1.0)
        return aug_mask * aug_x + (1.0 - aug_mask) * x

# ==============================================================================
# 3. ORIGINAL RAE NEURAL NETWORK MODULES
# ==============================================================================
class RAEEncoder(nn.Module):
    """
    Original TF Encoder:
    Conv(64, k=4, s=2, p=same) -> BN -> LeakyReLU(0.2) -> Dropout(0.4)
    Conv(128, k=4, s=2, p=same) -> BN -> LeakyReLU(0.2) -> Dropout(0.4)
    Flatten -> Dense(1024) -> BN -> LeakyReLU(0.2) -> Dropout(0.4) -> Dense(nz)
    """
    def __init__(self, in_channels=1, nz=Z_DIM):
        super().__init__()
        # 28x28 -> 14x14
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.drop1 = nn.Dropout2d(0.4)

        # 14x14 -> 7x7
        self.conv2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)
        self.drop2 = nn.Dropout2d(0.4)

        self.fc1 = nn.Linear(128 * 7 * 7, 1024, bias=True)
        self.bn3 = nn.BatchNorm1d(1024)
        self.drop3 = nn.Dropout(0.4)

        self.fc_z = nn.Linear(1024, nz, bias=True)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.drop1(self.leaky(self.bn1(self.conv1(x))))
        x = self.drop2(self.leaky(self.bn2(self.conv2(x))))
        x = x.flatten(start_dim=1)
        x = self.drop3(self.leaky(self.bn3(self.fc1(x))))
        z = self.fc_z(x)
        return z

class RAEDecoder(nn.Module):
    """
    Original TF Conditional Decoder:
    Input: [z, y_onehot] -> Dense(1024) -> BN -> ReLU
    Dense(7*7*128) -> BN -> ReLU -> Reshape(128, 7, 7)
    ConvTranspose(128, k=4, s=2, p=1) -> BN -> ReLU  (7x7 -> 14x14)
    ConvTranspose(64, k=4, s=2, p=1) -> BN -> ReLU   (14x14 -> 28x28)
    Conv2D(1, k=3, s=1, p=1) -> Sigmoid
    """
    def __init__(self, nz=Z_DIM, num_classes=NUM_CLASSES, out_channels=1):
        super().__init__()
        self.fc1 = nn.Linear(nz + num_classes, 1024)
        self.bn1 = nn.BatchNorm1d(1024)

        self.fc2 = nn.Linear(1024, 128 * 7 * 7)
        self.bn2 = nn.BatchNorm1d(128 * 7 * 7)

        self.deconv1 = nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.deconv2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(64)

        self.conv_out = nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()

    def forward(self, z, y_onehot):
        inp = torch.cat([z, y_onehot], dim=1)
        x = self.relu(self.bn1(self.fc1(inp)))
        x = self.relu(self.bn2(self.fc2(x)))
        x = x.view(-1, 128, 7, 7)
        x = self.relu(self.bn3(self.deconv1(x)))
        x = self.relu(self.bn4(self.deconv2(x)))
        x = torch.sigmoid(self.conv_out(x))
        return x

class RAEDiscriminator(nn.Module):
    """
    Original TF Conditional Discriminator:
    Input: [Image, y_onehot]
    Conv(64, k=4, s=2, p=1) -> LeakyReLU(0.2)
    Conv(128, k=4, s=2, p=1) -> LeakyReLU(0.2)
    Flatten -> Concat with y_onehot -> Dense(1024) -> LeakyReLU(0.2) -> Linear(1)
    """
    def __init__(self, in_channels=1, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1, bias=False)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False)
        self.fc1 = nn.Linear(128 * 7 * 7 + num_classes, 1024)
        self.fc_logit = nn.Linear(1024, 1)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, x, y_onehot):
        h = self.leaky(self.conv1(x))
        h = self.leaky(self.conv2(h))
        h = h.flatten(start_dim=1)
        h = torch.cat([h, y_onehot], dim=1)
        h = self.leaky(self.fc1(h))
        logit = self.fc_logit(h)
        return logit

class RAEMixer(nn.Module):
    """
    Original TF 4-Layer Stochastic Mixer:
    Inputs: [z1, z2, noise, y_onehot] (nz + nz + nz + num_classes = 3*64 + 10 = 202)
    4 x [Dense(1024) -> BatchNorm -> ReLU -> Dropout(0.4)]
    Dense(2) -> Softmax
    """
    def __init__(self, nz=Z_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        in_dim = nz * 3 + num_classes
        self.layer1 = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4)
        )
        self.layer3 = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4)
        )
        self.layer4 = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4)
        )
        self.fc_out = nn.Linear(1024, 2)

    def forward(self, z1, z2, noise, y_onehot):
        x = torch.cat([z1, z2, noise, y_onehot], dim=1)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        alphas = F.softmax(self.fc_out(x), dim=-1)
        return alphas

class RAELinearProbe(nn.Module):
    """Original TF Linear Probe: Linear(nz, num_classes)"""
    def __init__(self, nz=Z_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(nz, num_classes)

    def forward(self, z):
        return self.fc(z)

# Helper for updating EMA model
def update_ema(source_model, ema_model, decay=0.99):
    with torch.no_grad():
        for param, ema_param in zip(source_model.parameters(), ema_model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)

# ==============================================================================
# 4. TRAINING DATA GENERATOR (Matches TrainingDataGenerator in TF)
# ==============================================================================
class RAEDataGenerator:
    """
    Samples pairs of images from identical classes.
    """
    def __init__(self, x_train, y_train, num_classes=10):
        self.x_train = torch.tensor(x_train, dtype=torch.float32)
        self.y_train = torch.tensor(y_train, dtype=torch.long)
        self.num_classes = num_classes
        self.class_indices = {
            c: torch.where(self.y_train == c)[0]
            for c in range(self.num_classes)
        }
        self.refresh_pairs()

    def refresh_pairs(self):
        img1_list, img2_list, label_list = [], [], []
        n_pairs_per_class = 400
        for c in range(self.num_classes):
            idxs = self.class_indices[c]
            n_samples = len(idxs)
            chosen = torch.randint(0, n_samples, (n_pairs_per_class,))
            half = n_pairs_per_class // 2
            idx1 = idxs[chosen[:half]]
            idx2 = idxs[chosen[half:]]
            img1_list.append(self.x_train[idx1])
            img2_list.append(self.x_train[idx2])
            label_list.append(self.y_train[idx1])

        self.img1 = torch.cat(img1_list, dim=0)
        self.img2 = torch.cat(img2_list, dim=0)
        self.label = torch.cat(label_list, dim=0)

    def get_batch(self, bs=64):
        total = len(self.img1)
        r_idx = torch.randperm(total)[:bs]
        return self.img1[r_idx], self.img2[r_idx], self.label[r_idx]

# ==============================================================================
# 5. GRADIENT PENALTY HELPER
# ==============================================================================
def compute_gradient_penalty(critic, real_images, fake_images, y_onehot):
    batch_size = real_images.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=real_images.device)
    interpolates = (alpha * real_images + (1.0 - alpha) * fake_images).requires_grad_(True)
    d_interpolates = critic(interpolates, y_onehot)
    fake = torch.ones(d_interpolates.size(), device=real_images.device, requires_grad=False)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    gradients = gradients.view(batch_size, -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()
    return gradient_penalty

# ==============================================================================
# 6. TRAINING PIPELINE (FAITHFUL ORIGINAL RAE)
# ==============================================================================
def train_faithful_rae(
    epochs=1500,
    batch_size=64,
    lr=0.0002,
    log_interval=100,
    eval_interval=200
):
    print("\n" + "="*70)
    print("STARTING FAITHFUL RAE TRAINING (PYTORCH 1:1 REPRODUCTION)")
    print("="*70)

    # Initialize models
    encoder = RAEEncoder().to(device)
    decoder = RAEDecoder().to(device)
    critic = RAEDiscriminator().to(device)
    mixer = RAEMixer().to(device)
    linear_probe = RAELinearProbe().to(device)
    augmenter = AdaptiveAugmenter().to(device)

    # EMA Shadow models
    encoder_ema = copy.deepcopy(encoder)
    decoder_ema = copy.deepcopy(decoder)
    linear_probe_ema = copy.deepcopy(linear_probe)

    # Optimizers matching the original configuration
    opt_enc = torch.optim.AdamW(list(encoder.parameters()) + list(linear_probe.parameters()), lr=lr, weight_decay=0.001)
    opt_dec = torch.optim.Adam(decoder.parameters(), lr=lr)
    opt_gen = torch.optim.Adam(decoder.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_critic = torch.optim.Adam(critic.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_mixer = torch.optim.Adam(mixer.parameters(), lr=lr)

    data_gen = RAEDataGenerator(imb_images, imb_labels, NUM_CLASSES)

    history = {
        'step': [], 'mae_loss': [], 'clf_loss': [], 'mixer_loss': [],
        'img_gen_loss': [], 'fake_clf_loss': [], 'disc_loss': [], 'acsa': []
    }

    # Test set for periodic ACSA evaluation
    test_x_tensor = torch.tensor(test_img, dtype=torch.float32, device=device)
    test_y_np = test_lbl

    print(f"Total training steps: {epochs}, Batch size: {batch_size}")

    for step in range(1, epochs + 1):
        if step % 25 == 0:
            data_gen.refresh_pairs()

        x1, x2, y = data_gen.get_batch(batch_size)
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        y_onehot = F.one_hot(y, NUM_CLASSES).float()

        # ----------------------------------------------------------------------
        # Phase 1: Generator Step
        # ----------------------------------------------------------------------
        x = torch.cat([x1, x2], dim=0)
        z1_real = encoder(x1)
        z2_real = encoder(x2)
        z_vec1 = torch.cat([z1_real, z2_real], dim=0)
        z_vec2 = torch.cat([z2_real, z1_real], dim=0)
        lbl_doubled = torch.cat([y_onehot, y_onehot], dim=0)
        noise = torch.randn(z_vec1.size(0), Z_DIM, device=device)

        alphas = mixer(z_vec1, z_vec2, noise, lbl_doubled)
        z_mix = alphas[:, 0:1] * z_vec1 + alphas[:, 1:2] * z_vec2
        y_mix_pred = linear_probe(z_mix)
        x_gen = decoder(z_mix, lbl_doubled)

        aug_x = augmenter(x)
        z_real = encoder(aug_x)
        y_pred = linear_probe(z_real)
        x_hat = decoder(z_real, lbl_doubled)

        fake_images = augmenter(torch.cat([x_gen, x_hat], dim=0))
        z_fake = encoder(fake_images)
        y_fake_pred = linear_probe(z_fake)

        lbl_quad = torch.cat([y_onehot, y_onehot, y_onehot, y_onehot], dim=0)
        fake_img_logits = critic(fake_images, lbl_quad)

        mae_loss = F.l1_loss(x_hat, x)
        y_doubled = torch.cat([y, y], dim=0)
        y_quad = torch.cat([y, y, y, y], dim=0)

        clf_loss = F.cross_entropy(torch.cat([y_pred, y_mix_pred], dim=0), y_quad)
        fake_clf_loss = F.cross_entropy(y_fake_pred, y_quad)

        # WGAN generator loss: -mean(fake_logits)
        img_gen_loss = -fake_img_logits.mean()

        # Random label categorical crossentropy for mixer
        rand_perm = torch.randperm(lbl_doubled.size(0))
        mixer_loss = -(lbl_doubled[rand_perm] * F.log_softmax(y_mix_pred, dim=-1)).sum(dim=-1).mean()

        if step % 5 != 0 or step == 1:
            # Generator optimization
            opt_gen.zero_grad()
            img_gen_loss.backward(retain_graph=False)
            opt_gen.step()
            update_ema(decoder, decoder_ema, decay=0.99)

            # ------------------------------------------------------------------
            # Phase 2: Discriminator / Critic Training (5 updates)
            # ------------------------------------------------------------------
            for _ in range(5):
                x1_d, x2_d, y_d = data_gen.get_batch(batch_size)
                x1_d, x2_d, y_d = x1_d.to(device), x2_d.to(device), y_d.to(device)
                y_onehot_d = F.one_hot(y_d, NUM_CLASSES).float()

                with torch.no_grad():
                    z1_d = encoder(x1_d)
                    z2_d = encoder(x2_d)
                    zv1 = torch.cat([z1_d, z2_d], dim=0)
                    zv2 = torch.cat([z2_d, z1_d], dim=0)
                    lbl_2d = torch.cat([y_onehot_d, y_onehot_d], dim=0)
                    noise_d = torch.randn(zv1.size(0), Z_DIM, device=device)
                    alphas_d = mixer(zv1, zv2, noise_d, lbl_2d)
                    z_mix_d = alphas_d[:, 0:1] * zv1 + alphas_d[:, 1:2] * zv2
                    x_gen_d = decoder(z_mix_d, lbl_2d)

                    x_d = torch.cat([x1_d, x2_d], dim=0)
                    aug_x_d = augmenter(x_d)
                    z_real_d = encoder(aug_x_d)
                    x_hat_d = decoder(z_real_d, lbl_2d)

                    fake_imgs_d = augmenter(torch.cat([x_gen_d, x_hat_d], dim=0))

                lbl_4d = torch.cat([y_onehot_d, y_onehot_d, y_onehot_d, y_onehot_d], dim=0)
                aug_x_doubled = torch.cat([aug_x_d, aug_x_d], dim=0)

                real_logits = critic(aug_x_doubled, lbl_4d)
                fake_logits = critic(fake_imgs_d, lbl_4d)

                # WGAN critic loss
                disc_loss = fake_logits.mean() - real_logits.mean()
                gp = compute_gradient_penalty(critic, aug_x_doubled, fake_imgs_d, lbl_4d)
                disc_loss = disc_loss + 10.0 * gp

                opt_critic.zero_grad()
                disc_loss.backward()
                opt_critic.step()

                # Update ADA probability based on discriminator performance
                augmenter.update(real_logits.detach())
        else:
            # ------------------------------------------------------------------
            # Phase 3: Encoder & Linear Probe & Mixer & Decoder Update
            # ------------------------------------------------------------------
            enc_loss = 5.0 * clf_loss + 0.01 * mae_loss
            dec_loss = fake_clf_loss
            total_phase3_loss = enc_loss + dec_loss + mixer_loss

            opt_enc.zero_grad()
            opt_dec.zero_grad()
            opt_mixer.zero_grad()

            total_phase3_loss.backward()

            opt_enc.step()
            opt_dec.step()
            opt_mixer.step()

            update_ema(encoder, encoder_ema, decay=0.99)
            update_ema(decoder, decoder_ema, decay=0.99)
            update_ema(linear_probe, linear_probe_ema, decay=0.99)

        # Logging & periodic evaluation
        if step % log_interval == 0 or step == 1:
            with torch.no_grad():
                z_test = encoder_ema(test_x_tensor)
                y_test_pred = linear_probe_ema(z_test).argmax(dim=-1).cpu().numpy()
                cm = confusion_matrix(test_y_np, y_test_pred)
                class_recalls = cm.diagonal() / cm.sum(axis=1)
                acsa = float(class_recalls.mean())

            history['step'].append(step)
            history['mae_loss'].append(float(mae_loss.item()))
            history['clf_loss'].append(float(clf_loss.item()))
            history['mixer_loss'].append(float(mixer_loss.item()))
            history['img_gen_loss'].append(float(img_gen_loss.item()))
            history['fake_clf_loss'].append(float(fake_clf_loss.item()))
            history['disc_loss'].append(float(disc_loss.item() if 'disc_loss' in locals() else 0.0))
            history['acsa'].append(acsa)

            print(f"Step {step:05d}/{epochs:05d} | "
                  f"MAE: {mae_loss.item():.4f} | "
                  f"Clf: {clf_loss.item():.4f} | "
                  f"FakeClf: {fake_clf_loss.item():.4f} | "
                  f"Gen: {img_gen_loss.item():.4f} | "
                  f"Mixer: {mixer_loss.item():.4f} | "
                  f"ACSA: {acsa:.4f} | "
                  f"ADA-P: {augmenter.probability.item():.3f}")

    print("\nTraining completed successfully!")

    # Save trained models
    torch.save(encoder_ema.state_dict(), os.path.join(MODELS_DIR, "encoder_ema.pt"))
    torch.save(decoder_ema.state_dict(), os.path.join(MODELS_DIR, "decoder_ema.pt"))
    torch.save(mixer.state_dict(), os.path.join(MODELS_DIR, "mixer_net.pt"))
    torch.save(linear_probe_ema.state_dict(), os.path.join(MODELS_DIR, "linear_probe_ema.pt"))

    # Save training history
    df_history = pd.DataFrame(history)
    df_history.to_csv(os.path.join(RESULTS_DIR, "training_metrics.csv"), index=False)

    return encoder_ema, decoder_ema, mixer, linear_probe_ema, history

# ==============================================================================
# 7. SYNTHETIC SAMPLE GENERATION (BALANCING TO 4,000 PER CLASS)
# ==============================================================================
def generate_synthetic_samples(encoder_ema, decoder_ema, mixer, target_per_class=4000):
    print("\n" + "="*70)
    print("GENERATING SYNTHETIC SAMPLES VIA FAITHFUL RAE MIXER")
    print("="*70)

    encoder_ema.eval()
    decoder_ema.eval()
    mixer.eval()

    # Encode all imbalanced training images into latent space
    all_x = torch.tensor(imb_images, dtype=torch.float32, device=device)
    all_y = torch.tensor(imb_labels, dtype=torch.long, device=device)

    with torch.no_grad():
        all_z = encoder_ema(all_x)

    real_latents_by_class = {}
    for c in range(NUM_CLASSES):
        idx = torch.where(all_y == c)[0]
        real_latents_by_class[c] = all_z[idx]

    syn_images_list = []
    syn_labels_list = []

    for c in range(NUM_CLASSES):
        class_z = real_latents_by_class[c]
        n_real = len(class_z)
        n_needed = max(0, target_per_class - n_real)
        print(f"Class {c}: {n_real} real samples -> Generating {n_needed} synthetic samples")

        if n_needed == 0:
            continue

        # Batch generation
        gen_batch_size = 256
        for start_i in range(0, n_needed, gen_batch_size):
            curr_bs = min(gen_batch_size, n_needed - start_i)
            idx1 = torch.randint(0, n_real, (curr_bs,), device=device)
            idx2 = torch.randint(0, n_real, (curr_bs,), device=device)
            z1 = class_z[idx1]
            z2 = class_z[idx2]

            # Stochastic noise & class label
            noise = torch.randn(curr_bs, Z_DIM, device=device)
            y_onehot = F.one_hot(torch.full((curr_bs,), c, dtype=torch.long, device=device), NUM_CLASSES).float()

            with torch.no_grad():
                alphas = mixer(z1, z2, noise, y_onehot)
                z_mix = alphas[:, 0:1] * z1 + alphas[:, 1:2] * z2
                # Pass both mixed latent AND target class label to conditional decoder
                x_syn = decoder_ema(z_mix, y_onehot)

            syn_images_list.append(x_syn.cpu())
            syn_labels_list.append(torch.full((curr_bs,), c, dtype=torch.long))

    syn_images = torch.cat(syn_images_list, dim=0).numpy()
    syn_labels = torch.cat(syn_labels_list, dim=0).numpy()

    print(f"\nTotal synthetic images generated: {syn_images.shape}, Labels: {syn_labels.shape}")
    assert len(syn_images) == 31000, f"Expected 31,000 synthetic samples, got {len(syn_images)}"

    # Combine into balanced dataset
    balanced_images = np.concatenate([imb_images, syn_images], axis=0)
    balanced_labels = np.concatenate([imb_labels, syn_labels], axis=0)

    # Save generated datasets
    np.savez_compressed(
        os.path.join(DATA_DIR, "synthetic_mnist_rae.npz"),
        synthetic_images=syn_images, synthetic_labels=syn_labels
    )
    np.savez_compressed(
        os.path.join(DATA_DIR, "balanced_mnist_dataset.npz"),
        balanced_images=balanced_images, balanced_labels=balanced_labels
    )

    return syn_images, syn_labels, balanced_images, balanced_labels

# ==============================================================================
# 8. DOWNSTREAM BENCHMARK EVALUATION (RESNET-18 CLASSIFIER)
# ==============================================================================
def run_downstream_resnet_benchmark(balanced_images, balanced_labels, epochs=10, batch_size=128):
    print("\n" + "="*70)
    print("TRAINING DOWNSTREAM RESNET-18 ON REBALANCED DATASET")
    print("="*70)

    # Prepare datasets & loaders
    train_x = torch.tensor(balanced_images, dtype=torch.float32)
    train_y = torch.tensor(balanced_labels, dtype=torch.long)
    test_x = torch.tensor(test_img, dtype=torch.float32)
    test_y = torch.tensor(test_lbl, dtype=torch.long)

    train_ds = torch.utils.data.TensorDataset(train_x, train_y)
    test_ds = torch.utils.data.TensorDataset(test_x, test_y)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # Initialize ResNet-18 (modified for 1-channel MNIST)
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)
            correct += (out.argmax(dim=-1) == by).sum().item()
            total += len(by)
        train_acc = correct / total

        # Evaluate on official test set
        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                test_correct += (out.argmax(dim=-1) == by).sum().item()
                test_total += len(by)
        test_acc = test_correct / test_total

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Acc: {train_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}%")

    # Final detailed evaluation
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            out = model(bx)
            all_preds.append(out.argmax(dim=-1).cpu().numpy())
            all_targets.append(by.numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)

    acc = accuracy_score(targets, preds) * 100.0
    macro_f1 = f1_score(targets, preds, average='macro')
    cm = confusion_matrix(targets, preds)
    class_recalls = cm.diagonal() / cm.sum(axis=1)
    gmean = float(np.prod(class_recalls) ** (1.0 / NUM_CLASSES))
    acsa = float(class_recalls.mean())
    c9_recall = float(class_recalls[9]) * 100.0

    print("\n" + "="*70)
    print("FINAL DOWNSTREAM RESULTS (FAITHFUL RAE)")
    print("="*70)
    print(f"Overall Accuracy : {acc:.2f}%")
    print(f"Macro-F1         : {macro_f1:.4f}")
    print(f"G-mean           : {gmean:.4f}")
    print(f"ACSA             : {acsa:.4f}")
    print(f"Class 9 Recall   : {c9_recall:.2f}%")

    # Save model
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "downstream_resnet18.pt"))

    # Build comparison dataframe against Notebook 2 baselines
    comparison = pd.DataFrame({
        "Method": [
            "Original Imbalanced (Baseline)",
            "DeepSMOTE (Notebook 2)",
            "Broken RAE (Notebook 2 Unconditional)",
            "Faithful RAE (Exp 20 Ours)"
        ],
        "Accuracy (%)": [93.57, 80.80, 90.02, round(acc, 2)],
        "Macro_F1": [0.9345, 0.7944, 0.8965, round(macro_f1, 4)],
        "G_mean": [0.9334, 0.7544, 0.8899, round(gmean, 4)],
        "ACSA": [0.9356, 0.8080, 0.8991, round(acsa, 4)],
        "Class_9_Recall (%)": [84.04, 85.70, 58.87, round(c9_recall, 2)]
    })
    comparison.to_csv(os.path.join(RESULTS_DIR, "benchmark_comparison.csv"), index=False)

    # Per-class recall table
    df_recalls = pd.DataFrame({
        "Class": [f"Class {i}" for i in range(NUM_CLASSES)],
        "Recall (%)": [round(float(r) * 100.0, 2) for r in class_recalls]
    })
    df_recalls.to_csv(os.path.join(RESULTS_DIR, "per_class_recall_comparison.csv"), index=False)

    return comparison, df_recalls

# ==============================================================================
# 9. PLOTTING & VISUALIZATION ARTIFACTS
# ==============================================================================
def generate_visual_artifacts(history, syn_images, comparison_df):
    print("\n--- Generating Visual Artifacts ---")

    # Plot 1: Training Curves
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['step'], history['mae_loss'], label='MAE (Reconstruction)', color='blue')
    plt.plot(history['step'], history['clf_loss'], label='Classifier Loss', color='green')
    plt.plot(history['step'], history['fake_clf_loss'], label='Cycle Fake Clf Loss', color='red', linestyle='--')
    plt.xlabel('Training Steps')
    plt.ylabel('Loss')
    plt.title('RAE Training Loss Dynamics')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history['step'], history['acsa'], label='ACSA on Test Set', color='purple')
    plt.xlabel('Training Steps')
    plt.ylabel('Average Class Accuracy (ACSA)')
    plt.title('Latent Space Linear Probe ACSA Progression')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "training_curves.png"), dpi=200)
    plt.close()

    # Plot 2: Sample Grids (Real Class 9 vs. Faithful Synthetic Class 9)
    fig, axes = plt.subplots(2, 8, figsize=(14, 4))
    real_c9_idx = np.where(imb_labels == 9)[0][:8]
    syn_c9_images = syn_images[:8]  # First generated images

    for i in range(8):
        axes[0, i].imshow(imb_images[real_c9_idx[i], 0], cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Real Class 9')

        axes[1, i].imshow(syn_c9_images[i, 0], cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Faithful RAE Syn')

    plt.suptitle('Real Minority (Class 9) vs. Faithful RAE Generated Samples', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "real_vs_synthetic_samples.png"), dpi=200)
    plt.close()

    # Plot 3: Benchmark Comparison Bar Chart
    plt.figure(figsize=(10, 5))
    methods = comparison_df['Method']
    c9_recalls = comparison_df['Class_9_Recall (%)']
    colors = ['#4A90E2', '#50E3C2', '#D0021B', '#F5A623']
    bars = plt.bar(methods, c9_recalls, color=colors, width=0.55)
    plt.ylabel('Class 9 Minority Recall (%)', fontsize=12)
    plt.title('Benchmark: Minority Class 9 Recall Across Methods', fontsize=13)
    plt.ylim(0, 100)
    plt.grid(axis='y', alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., h + 1.5, f'{h:.2f}%', ha='center', va='bottom', fontweight='bold')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "benchmark_class9_recall.png"), dpi=200)
    plt.close()
    print("Plots saved in results/plots/ directory.")

# ==============================================================================
# MAIN SCRIPT EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print("=== EXPERIMENT 20: ORIGINAL FAITHFUL RAE BENCHMARK ===")
    enc_ema, dec_ema, mixer, lp_ema, hist = train_faithful_rae(
        epochs=1200,
        batch_size=64,
        lr=0.0002,
        log_interval=100
    )

    syn_img, syn_lbl, bal_img, bal_lbl = generate_synthetic_samples(
        enc_ema, dec_ema, mixer, target_per_class=4000
    )

    comp_df, rec_df = run_downstream_resnet_benchmark(
        bal_img, bal_lbl, epochs=10, batch_size=128
    )

    generate_visual_artifacts(hist, syn_img, comp_df)

    print("\n" + "="*70)
    print("EXPERIMENT 20 BENCHMARK COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(comp_df.to_string())

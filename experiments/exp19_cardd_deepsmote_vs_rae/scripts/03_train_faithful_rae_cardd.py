"""
EXPERIMENT 19: STEP 3 - TRAIN FAITHFUL ORIGINAL RAE (CARDD 2-CLASS DATASET)
=============================================================================
Translates the authentic OverSampling RAE formulation from Experiment 20
to the CarDD 2-Class vehicle damage dataset (224x224 RGB, 2 classes):
  1. Class-Conditional Decoder: [z, y_onehot] -> Image (224x224x3)
  2. Class-Conditional Critic: [Image, y_onehot] -> Logit
  3. 4-Layer Stochastic Mixer with noise and label conditioning:
     [z1, z2, noise, y_onehot] -> alphas [alpha1, alpha2] -> z_mix
  4. Adaptive Augmenter (ADA) with dynamic probability updating
  5. Exact alternating 3-Phase training:
     - Phase 1: Generator Loss (-mean(fake_logits))
     - Phase 2: Discriminator / Critic WGAN-GP + ADA
     - Phase 3: Encoder + Decoder + Mixer (enc_loss + dec_loss + mixer_loss)
  6. Exponential Moving Average (EMA, decay=0.99) shadow models
"""

import os
import sys
import copy
import time
import numpy as np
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
RESULTS_DIR = os.path.join(EXP_DIR, "results")

for d in [EMBEDDINGS_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

print("=" * 80)
print("EXPERIMENT 19: STEP 3 - TRAINING FAITHFUL ORIGINAL RAE ON CARDD DATASET")
print("=" * 80)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# 1. Load CarDD dataset info
emb_info_path = os.path.join(EMBEDDINGS_DIR, "cardd_dinov2_embeddings.npz")
raw = np.load(emb_info_path, allow_pickle=True)
paths = raw["paths"]
labels = raw["labels"].astype(np.int64)

NUM_CLASSES = 2
Z_DIM = 64
IMG_SIZE = 224

class CarDDImageDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        lbl = self.labels[idx]
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=0)
        return self.transform(img), lbl

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

dataset = CarDDImageDataset(paths, labels, transform)
loader = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True)

# 2. Adaptive Augmenter (ADA)
class AdaptiveAugmenter(nn.Module):
    def __init__(self, target_acc=0.85, integration_steps=500):
        super().__init__()
        self.target_acc = target_acc
        self.integration_steps = integration_steps
        self.register_buffer("probability", torch.tensor(0.0))

    def update(self, real_logits):
        step_acc = 0.5 * (1.0 + torch.sign(real_logits)).mean()
        acc_error = step_acc - self.target_acc
        new_prob = torch.clamp(self.probability + acc_error / self.integration_steps, 0.0, 1.0)
        self.probability.copy_(new_prob)

    def forward(self, x):
        if not self.training or self.probability.item() <= 0.0:
            return x
        bs = x.size(0)
        aug_mask = (torch.rand(bs, 1, 1, 1, device=x.device) < self.probability).float()
        
        # Horizontal flip
        flip_mask = torch.rand(bs, 1, 1, 1, device=x.device) < 0.5
        aug_x = torch.where(flip_mask, torch.flip(x, dims=[-1]), x)
        
        # Small translation (+-4 pixels)
        sx = torch.randint(-4, 5, (bs,), device=x.device)
        sy = torch.randint(-4, 5, (bs,), device=x.device)
        aug_shifted = torch.zeros_like(aug_x)
        for i in range(bs):
            aug_shifted[i] = torch.roll(aug_x[i], shifts=(sy[i].item(), sx[i].item()), dims=(-2, -1))
        aug_x = aug_shifted
        
        # Brightness
        brightness = (torch.rand(bs, 1, 1, 1, device=x.device) - 0.5) * 0.2
        aug_x = torch.clamp(aug_x + brightness, 0.0, 1.0)
        return aug_mask * aug_x + (1.0 - aug_mask) * x

# 3. Faithful RAE Modules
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

class RAEDiscriminator(nn.Module):
    def __init__(self, in_channels=3, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc1 = nn.Linear(512 * 7 * 7 + num_classes, 256)
        self.fc_logit = nn.Linear(256, 1)
        self.leaky = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, y_onehot):
        h = self.conv(x)
        h = h.flatten(start_dim=1)
        h = torch.cat([h, y_onehot], dim=1)
        h = self.leaky(self.fc1(h))
        return self.fc_logit(h)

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

class RAELinearProbe(nn.Module):
    def __init__(self, nz=Z_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(nz, num_classes)

    def forward(self, z):
        return self.fc(z)

def update_ema(source_model, ema_model, decay=0.99):
    with torch.no_grad():
        for param, ema_param in zip(source_model.parameters(), ema_model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)

def compute_gradient_penalty(critic, real_images, fake_images, y_onehot):
    bs = real_images.size(0)
    alpha = torch.rand(bs, 1, 1, 1, device=real_images.device)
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
    gradients = gradients.view(bs, -1)
    return ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()

# 4. Training Loop
encoder_save = os.path.join(MODELS_DIR, "rae_encoder_ema.pt")
decoder_save = os.path.join(MODELS_DIR, "rae_decoder_ema.pt")
mixer_save = os.path.join(MODELS_DIR, "rae_mixer.pt")
probe_save = os.path.join(MODELS_DIR, "rae_linear_probe_ema.pt")

print("Initializing Faithful RAE modules and EMA shadows...")
encoder = RAEEncoder().to(device)
decoder = RAEDecoder().to(device)
critic = RAEDiscriminator().to(device)
mixer = RAEMixer().to(device)
linear_probe = RAELinearProbe().to(device)
augmenter = AdaptiveAugmenter().to(device)

encoder_ema = copy.deepcopy(encoder)
decoder_ema = copy.deepcopy(decoder)
linear_probe_ema = copy.deepcopy(linear_probe)

lr = 0.0002
opt_enc = torch.optim.AdamW(list(encoder.parameters()) + list(linear_probe.parameters()), lr=lr, weight_decay=1e-3)
opt_dec = torch.optim.Adam(decoder.parameters(), lr=lr)
opt_gen = torch.optim.Adam(decoder.parameters(), lr=lr, betas=(0.5, 0.9))
opt_critic = torch.optim.Adam(critic.parameters(), lr=lr, betas=(0.5, 0.9))
opt_mixer = torch.optim.Adam(mixer.parameters(), lr=lr)

epochs = 12
print(f"Training Faithful RAE for {epochs} epochs on {device}...")
t0 = time.time()
step = 0

for epoch in range(1, epochs + 1):
    for imgs, lbls in loader:
        step += 1
        imgs, lbls = imgs.to(device), lbls.to(device)
        bs = imgs.size(0)
        y_onehot = F.one_hot(lbls, NUM_CLASSES).float()
        half = bs // 2

        if step % 2 == 1:
            # Phase 1 & 2: Critic & Generator
            with torch.no_grad():
                z = encoder(imgs)
                z1, z2 = z[:half], z[half:2*half]
                y1_onehot = y_onehot[:half]
                noise = torch.randn(half, Z_DIM, device=device)
                alphas = mixer(z1, z2, noise, y1_onehot)
                z_mix = alphas[:, 0:1] * z1 + alphas[:, 1:2] * z2
            
            fake_imgs = decoder(z_mix, y1_onehot)
            fake_logits_g = critic(augmenter(fake_imgs), y1_onehot)
            gen_loss = -fake_logits_g.mean()
            opt_gen.zero_grad()
            gen_loss.backward()
            opt_gen.step()
            update_ema(decoder, decoder_ema, decay=0.99)

            real_logits = critic(augmenter(imgs[:half]), y1_onehot)
            fake_logits_d = critic(augmenter(fake_imgs.detach()), y1_onehot)
            gp = compute_gradient_penalty(critic, imgs[:half], fake_imgs.detach(), y1_onehot)
            critic_loss = fake_logits_d.mean() - real_logits.mean() + 10.0 * gp
            opt_critic.zero_grad()
            critic_loss.backward()
            opt_critic.step()
            augmenter.update(real_logits.detach())
        else:
            # Phase 3: Encoder + Decoder + Mixer Cycle Consistency
            z = encoder(imgs)
            clf_preds = linear_probe(z)
            clf_loss = F.cross_entropy(clf_preds, lbls)

            z1, z2 = z[:half], z[half:2*half]
            y1 = lbls[:half]
            y1_onehot = y_onehot[:half]
            noise = torch.randn(half, Z_DIM, device=device)

            alphas = mixer(z1, z2, noise, y1_onehot)
            z_mix = alphas[:, 0:1] * z1 + alphas[:, 1:2] * z2
            mix_preds = linear_probe(z_mix)
            mixer_loss = F.cross_entropy(mix_preds, y1)

            rec_imgs = decoder(z, y_onehot)
            mae_loss = F.l1_loss(rec_imgs, imgs)

            fake_imgs = decoder(z_mix, y1_onehot)
            fake_z = encoder(fake_imgs)
            fake_preds = linear_probe(fake_z)
            fake_clf_loss = F.cross_entropy(fake_preds, y1)

            total_loss = 5.0 * clf_loss + 0.01 * mae_loss + fake_clf_loss + mixer_loss
            opt_enc.zero_grad()
            opt_dec.zero_grad()
            opt_mixer.zero_grad()
            total_loss.backward()
            opt_enc.step()
            opt_dec.step()
            opt_mixer.step()

            update_ema(encoder, encoder_ema, decay=0.99)
            update_ema(decoder, decoder_ema, decay=0.99)
            update_ema(linear_probe, linear_probe_ema, decay=0.99)

    if epoch % 3 == 0 or epoch == epochs:
        elapsed = time.time() - t0
        print(f"  Epoch [{epoch:02d}/{epochs:02d}] completed ({elapsed:.1f}s elapsed)")

torch.save(encoder_ema.state_dict(), encoder_save)
torch.save(decoder_ema.state_dict(), decoder_save)
torch.save(mixer.state_dict(), mixer_save)
torch.save(linear_probe_ema.state_dict(), probe_save)
print("Faithful RAE models successfully trained and saved!")
print("\n[SUCCESS] Faithful RAE Training Complete.")

"""
Frozen Meta DINOv2 ViT-S/14 (384-D [CLS] token) feature extractor (Section 2.5.2).
"""

from typing import List
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ImagePathDataset(Dataset):
    """Dataset loading RGB images and applying DINOv2 224x224 preprocessing."""

    def __init__(self, image_paths: List[str], labels: List[int]):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def extract_dinov2_embeddings(
    image_paths: List[str],
    labels: List[int],
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract 384-dimensional [CLS] token embeddings from frozen facebookresearch/dinov2
    dinov2_vits14 backbone.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device)
    model.eval()

    loader = DataLoader(
        ImagePathDataset(image_paths, labels),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    feats, out_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            emb = model(xb.to(device)).cpu().numpy()
            feats.append(emb)
            out_labels.append(yb.numpy())
    return np.vstack(feats).astype(np.float32), np.concatenate(out_labels).astype(np.int32)

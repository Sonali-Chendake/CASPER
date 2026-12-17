"""
Downstream classification metrics (Section 2.5.4, Eqs. 24-26) and standard
classifiers (Section 2.5.3: MLP linear probe, SVM-RBF, Random Forest).
"""

from typing import Dict, Tuple
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.svm import SVC
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def compute_imbalanced_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute ACSA (Eq. 24), G-Mean (Eq. 25), and Macro-F1 (Eq. 26) as percentages.
    """
    cm = confusion_matrix(y_true, y_pred)
    per_class_recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    acsa = float(np.mean(per_class_recall) * 100.0)
    g_mean = float(np.prod(per_class_recall) ** (1.0 / len(per_class_recall)) * 100.0)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0)
    return {"ACSA": acsa, "G_Mean": g_mean, "Macro_F1": macro_f1}


class PaperMLPProbe(nn.Module):
    """
    Two-hidden-layer MLP head specified in Section 2.5.3:
      Linear(d, 256) -> BN -> ReLU -> Dropout(0.3)
      -> Linear(256, 128) -> BN -> ReLU -> Dropout(0.2)
      -> Linear(128, C)
    """

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_mlp_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    seed: int = 42,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Dict[str, float]:
    """Train and evaluate PaperMLPProbe with deterministic seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PaperMLPProbe(X_train.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(ds) > batch_size)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32).to(device))
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    return compute_imbalanced_metrics(y_test, preds)


def evaluate_nonparametric_classifiers(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Evaluate RBF-SVM (C=1.0, gamma='scale') and Random Forest (100 trees, gini)."""
    svm = SVC(C=1.0, gamma="scale", kernel="rbf", random_state=seed)
    svm.fit(X_train, y_train)
    svm_metrics = compute_imbalanced_metrics(y_test, svm.predict(X_test))

    rf = RandomForestClassifier(
        n_estimators=100, criterion="gini", random_state=seed, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_metrics = compute_imbalanced_metrics(y_test, rf.predict(X_test))

    return {"SVM_RBF": svm_metrics, "Random_Forest": rf_metrics}

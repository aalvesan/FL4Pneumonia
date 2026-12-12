import hashlib
import random
import string

import numpy as np
import torch
import torch.nn as nn
from opacus import PrivacyEngine
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset, Subset

# setup
SEED = 0
BATCH_SIZE = 32
LR = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
PATIENCE = 8
MAX_GRAD_NORM = 2.0
DP_LR = 0.005
DELTA = 1e-5
MASK_SCALE = 2**24

# choose aggregation methods
ALGORITHMS = ("fedavg",)

# create a class imbalance across sites, one share per site
PNEUMONIA_SHARES = (0.6, 0.3, 0.1)
NORMAL_SHARES = (0.1, 0.3, 0.6)
assert len(PNEUMONIA_SHARES) == len(NORMAL_SHARES)
N_SITES = len(PNEUMONIA_SHARES)
SITES = string.ascii_uppercase[:N_SITES]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_data_per_site(data: Dataset) -> list[Subset]:
    labels = data.labels.squeeze()
    rng = np.random.default_rng(SEED)
    parts: list[list[np.ndarray]] = [[] for _ in range(N_SITES)]

    for cls, shares in ((1, PNEUMONIA_SHARES), (0, NORMAL_SHARES)):
        idx = rng.permutation(np.where(labels == cls)[0])
        cuts = (np.cumsum(shares)[:-1] * len(idx)).astype(int)
        for part, chunk in zip(parts, np.split(idx, cuts)):
            part.append(chunk)

    indices = [np.concatenate(part) for part in parts]
    assert np.array_equal(np.sort(np.concatenate(indices)), np.arange(len(labels)))
    return [Subset(data, idx.tolist()) for idx in indices]


# model architecture
class PneumoCNN(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)
        return x


def evaluate(model: nn.Module, loader: DataLoader) -> dict[str, float]:

    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = torch.zeros(2)
    count = torch.zeros(2)

    model.eval()
    with torch.no_grad():
        for x, y in loader:
            y = y.squeeze(1)
            logits = model(x)
            total_loss += loss_fn(logits, y).item()
            pred = logits.argmax(dim=1)
            for cls in (0, 1):
                is_cls = y == cls
                count[cls] += is_cls.sum()
                correct[cls] += (pred[is_cls] == cls).sum()

    n = count.sum()
    return {
        "Loss": total_loss / n.item(),
        "Accuracy": (correct.sum() / n).item(),
        # type I error: rate of normal results classified as pneumonia
        "False_positive_rate": (1 - correct[0] / count[0]).item(),
        # type II error: rate of pneumonia cases classified as normal
        "False_negative_rate": (1 - correct[1] / count[1]).item(),
        "N_normal": int(count[0]),
        "N_pneumonia": int(count[1]),
    }


def average_metrics(per_site: list[dict[str, float]]) -> dict[str, float]:
    normal = [m["N_normal"] for m in per_site]
    pneumonia = [m["N_pneumonia"] for m in per_site]
    total = [a + b for a, b in zip(normal, pneumonia)]
    weights = {
        "Loss": total,
        "Accuracy": total,
        "False_positive_rate": normal,
        "False_negative_rate": pneumonia,
    }
    return {
        key: sum(m[key] * n for m, n in zip(per_site, w) if n) / sum(w)
        for key, w in weights.items()
    }


def get_roc(model: nn.Module, loader: DataLoader) -> dict:
    labels = []
    scores = []

    model.eval()
    with torch.no_grad():
        for x, y in loader:
            scores.append(torch.softmax(model(x), dim=1)[:, 1])
            labels.append(y.squeeze(1))

    labels = torch.cat(labels).numpy()
    scores = torch.cat(scores).numpy()
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )
    return {
        "False_positive_rate": false_positive_rate.tolist(),
        "True_positive_rate": true_positive_rate.tolist(),
        "Thresholds": np.minimum(thresholds, 2).tolist(),
        "AUC": float(roc_auc_score(labels, scores)),
    }


def average_roc(rocs: list[dict], per_site: list[dict[str, float]]) -> dict:
    thresholds = np.unique(np.concatenate([roc["Thresholds"] for roc in rocs]))[::-1]
    false_positives = np.zeros(len(thresholds))
    true_positives = np.zeros(len(thresholds))
    for roc, metrics in zip(rocs, per_site):
        index = np.searchsorted(-np.array(roc["Thresholds"]), -thresholds, side="right") - 1
        false_positives += np.array(roc["False_positive_rate"])[index] * metrics["N_normal"]
        true_positives += np.array(roc["True_positive_rate"])[index] * metrics["N_pneumonia"]
    false_positive_rate = false_positives / sum(m["N_normal"] for m in per_site)
    true_positive_rate = true_positives / sum(m["N_pneumonia"] for m in per_site)
    return {
        "False_positive_rate": false_positive_rate.tolist(),
        "True_positive_rate": true_positive_rate.tolist(),
        "AUC": float(np.trapezoid(true_positive_rate, false_positive_rate)),
    }


def client_update(
    model: nn.Module,
    loader: DataLoader,
    epochs: int,
    class_weights: torch.Tensor | None = None,
    privacy: PrivacyEngine | None = None,
    noise: float = 0.0,
) -> None:

    loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="none" if noise else "mean")
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=DP_LR if noise else LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )
    model.train()
    if noise:
        model, optimizer, loader = privacy.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            noise_multiplier=noise,
            max_grad_norm=MAX_GRAD_NORM,
        )

    for _ in range(epochs):
        for x, y in loader:
            y = y.squeeze(1)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y).mean()
            loss.backward()
            optimizer.step()
    if noise:
        model.remove_hooks()


def mask(
    weights: dict[str, torch.Tensor],
    n_samples: int,
    secrets: dict[int, bytes],
    client_id: int,
    round_tag: str,
) -> dict[str, torch.Tensor]:
    masked = {}
    for name, tensor in weights.items():
        masked[name] = torch.round(tensor.double() * n_samples * MASK_SCALE).long()
        for other, secret in secrets.items():
            stream = hashlib.shake_256(secret + f"{round_tag}/{name}".encode())
            pad = bytearray(stream.digest(8 * tensor.numel()))
            pad = torch.frombuffer(pad, dtype=torch.int64).view(tensor.shape)
            masked[name] += pad if client_id < other else -pad
    return masked


def aggregate(
    weights: list[dict[str, torch.Tensor]], sizes: list[int], algorithm: str = "fedavg"
) -> dict[str, torch.Tensor]:
    if algorithm == "fedavg":
        scale = MASK_SCALE * sum(sizes)
        return {name: sum(w[name] for w in weights) / scale for name in weights[0]}
    raise ValueError(f"unknown algorithm '{algorithm}'")

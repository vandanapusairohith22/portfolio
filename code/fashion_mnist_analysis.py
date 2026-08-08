"""Compare a dense ANN and a CNN on Fashion-MNIST image data.

The included CSV files are a compact, reproducible sample derived from the
Fashion-MNIST dataset listed on Kaggle. Each row has 784 grayscale pixel values
and one class label. The script demonstrates data validation, normalization,
model training, validation-based early stopping, evaluation, and visual evidence.

Run from the portfolio root:
    python code/fashion_mnist_analysis.py

Generated outputs:
    assets/fashion-mnist-samples.png
    assets/learning-curves.png
    assets/cnn-confusion-matrix.png
    code/model_results.json
"""
from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ASSET_DIR = ROOT / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 40
PATIENCE = 8
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate a Fashion-MNIST CSV with the label in the final column."""
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")

    frame = pd.read_csv(path)
    if frame.shape[1] != 785:
        raise ValueError(f"Expected 785 columns, found {frame.shape[1]} in {path.name}")
    if frame.isna().any().any():
        raise ValueError(f"Missing values detected in {path.name}")

    pixels = frame.iloc[:, :-1].to_numpy(dtype=np.float32)
    labels = frame.iloc[:, -1].to_numpy(dtype=np.int64)
    if pixels.min() < 0 or pixels.max() > 255:
        raise ValueError(f"Pixel values outside 0-255 in {path.name}")
    if not set(np.unique(labels)).issubset(set(range(10))):
        raise ValueError(f"Unexpected class label in {path.name}")

    return pixels.reshape(-1, 1, 28, 28) / 255.0, labels


class ImageDataset(Dataset):
    """Tensor dataset with optional horizontal-flip augmentation."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.images = torch.tensor(images, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index].clone()
        if self.augment and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[2])
        return image, self.labels[index]


class DenseANN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.40),
            nn.Linear(128, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            predictions.extend(model(images).argmax(dim=1).tolist())
            targets.extend(labels.tolist())
    return np.asarray(targets), np.asarray(predictions)


def accuracy(model: nn.Module, loader: DataLoader) -> float:
    targets, predictions = predict(model, loader)
    return float(accuracy_score(targets, predictions))


def train_with_early_stopping(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
) -> tuple[nn.Module, list[float], list[float], int]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = nn.CrossEntropyLoss()
    best_state = deepcopy(model.state_dict())
    best_validation = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    train_history: list[float] = []
    validation_history: list[float] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()

        train_score = accuracy(model, train_loader)
        validation_score = accuracy(model, validation_loader)
        train_history.append(train_score)
        validation_history.append(validation_score)

        if validation_score > best_validation:
            best_validation = validation_score
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, train_history, validation_history, best_epoch


def save_sample_grid(images: np.ndarray, labels: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for index, axis in enumerate(axes.flat):
        axis.imshow(images[index, 0], cmap="gray")
        axis.set_title(CLASS_NAMES[int(labels[index])], fontsize=9)
        axis.axis("off")
    fig.suptitle("Fashion-MNIST sample images", fontsize=14)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "fashion-mnist-samples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_learning_curves(
    ann_train: list[float], ann_validation: list[float],
    cnn_train: list[float], cnn_validation: list[float],
) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.plot(range(1, len(ann_train) + 1), ann_train, label="ANN train")
    axis.plot(range(1, len(ann_validation) + 1), ann_validation, label="ANN validation")
    axis.plot(range(1, len(cnn_train) + 1), cnn_train, label="CNN train")
    axis.plot(range(1, len(cnn_validation) + 1), cnn_validation, label="CNN validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0.20, 1.0)
    axis.set_title("Learning curves with validation-based early stopping")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "learning-curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(labels: np.ndarray, predictions: np.ndarray) -> None:
    matrix = confusion_matrix(labels, predictions, labels=np.arange(10))
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_title("CNN confusion matrix on the held-out test set")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks(np.arange(10), CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    axis.set_yticks(np.arange(10), CLASS_NAMES, fontsize=8)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "cnn-confusion-matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_loaders(
    images: np.ndarray,
    labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    augment: bool,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_indices, validation_indices = train_test_split(
        np.arange(len(labels)),
        test_size=0.20,
        random_state=SEED,
        stratify=labels,
    )
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        ImageDataset(images[train_indices], labels[train_indices], augment=augment),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        ImageDataset(images[validation_indices], labels[validation_indices]),
        batch_size=128,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(test_images), torch.tensor(test_labels)),
        batch_size=128,
        shuffle=False,
    )
    return train_loader, validation_loader, test_loader


def main() -> None:
    set_seed()
    train_images, train_labels = load_csv(DATA_DIR / "fashion_train.csv")
    test_images, test_labels = load_csv(DATA_DIR / "fashion_test.csv")
    save_sample_grid(test_images, test_labels)

    ann_train_loader, ann_validation_loader, test_loader = create_loaders(
        train_images, train_labels, test_images, test_labels, augment=False
    )
    ann, ann_train_history, ann_validation_history, ann_best_epoch = train_with_early_stopping(
        DenseANN(), ann_train_loader, ann_validation_loader
    )
    ann_test_accuracy = accuracy(ann, test_loader)

    set_seed()
    cnn_train_loader, cnn_validation_loader, test_loader = create_loaders(
        train_images, train_labels, test_images, test_labels, augment=True
    )
    cnn, cnn_train_history, cnn_validation_history, cnn_best_epoch = train_with_early_stopping(
        SmallCNN(), cnn_train_loader, cnn_validation_loader
    )
    true_labels, cnn_predictions = predict(cnn, test_loader)
    cnn_test_accuracy = float(accuracy_score(true_labels, cnn_predictions))

    save_learning_curves(
        ann_train_history,
        ann_validation_history,
        cnn_train_history,
        cnn_validation_history,
    )
    save_confusion_matrix(true_labels, cnn_predictions)

    report = classification_report(
        true_labels,
        cnn_predictions,
        labels=np.arange(10),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    results = {
        "seed": SEED,
        "training_rows": int(len(train_labels)),
        "validation_rows": int(round(len(train_labels) * 0.20)),
        "test_rows": int(len(test_labels)),
        "ann_best_epoch": ann_best_epoch,
        "cnn_best_epoch": cnn_best_epoch,
        "ann_test_accuracy": round(ann_test_accuracy, 4),
        "cnn_test_accuracy": round(cnn_test_accuracy, 4),
        "cnn_macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "cnn_weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "ann_validation_accuracy": round(max(ann_validation_history), 4),
        "cnn_validation_accuracy": round(max(cnn_validation_history), 4),
        "ann_epochs_run": len(ann_validation_history),
        "cnn_epochs_run": len(cnn_validation_history),
    }
    result_path = Path(__file__).with_name("model_results.json")
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

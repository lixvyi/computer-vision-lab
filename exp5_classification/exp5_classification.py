"""实验5《图像分类》（课外选做）

任务：
1. MNIST 手写数字：像素特征 + 线性 SVM，以及小型卷积神经网络
2. Olivetti 人脸：PCA 特征脸 + 线性 SVM，以及小型卷积神经网络

记录准确率、训练时间、参数量和若干预测样本。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 2026
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cpu")


class DigitCNN(nn.Module):
    """两层 3×3 卷积，沿用 VGG 用小卷积核堆叠、再接全连接分类的思路。输入 1×28×28。"""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class FaceCNN(nn.Module):
    """三层 3×3 卷积。输入 1×64×64，输出 40 个身份。"""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 40),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train_cnn(model: nn.Module, loader: DataLoader, epochs: int, lr: float = 1e-3) -> list[float]:
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history: list[float] = []
    model.train()
    for _epoch in range(epochs):
        total, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(yb)
            seen += len(yb)
        history.append(total / seen)
    return history


@torch.no_grad()
def predict_cnn(model: nn.Module, images: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    preds = []
    for start in range(0, len(images), batch):
        logits = model(images[start:start + batch].to(DEVICE))
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def plot_confusion(ax, y_true: np.ndarray, y_pred: np.ndarray, title: str, n_class: int) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(n_class))
    ax.imshow(matrix, cmap="Blues")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")


def save_digit_samples(images: np.ndarray, labels: np.ndarray, preds_svm: np.ndarray, preds_cnn: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.6), dpi=140)
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(images[i, 0], cmap="gray")
        ax.set_title(f"真{labels[i]} SVM{preds_svm[i]} CNN{preds_cnn[i]}", fontsize=8)
        ax.axis("off")
    fig.suptitle("MNIST 测试样本：真实标签 / 线性 SVM / CNN", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "02_mnist_samples.png", bbox_inches="tight")
    plt.close(fig)


def run_mnist() -> dict:
    transform = transforms.ToTensor()
    train_set = datasets.MNIST(str(DATA), train=True, download=True, transform=transform)
    test_set = datasets.MNIST(str(DATA), train=False, download=True, transform=transform)
    x_train = train_set.data.numpy().astype(np.float32) / 255.0
    y_train = train_set.targets.numpy()
    x_test = test_set.data.numpy().astype(np.float32) / 255.0
    y_test = test_set.targets.numpy()

    flat_train = x_train.reshape(len(x_train), -1)
    flat_test = x_test.reshape(len(x_test), -1)
    scaler = StandardScaler()
    t0 = time.perf_counter()
    z_train = scaler.fit_transform(flat_train)
    svm = SGDClassifier(loss="hinge", alpha=1e-4, max_iter=40, tol=1e-3, random_state=SEED)
    svm.fit(z_train, y_train)
    svm_train_sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    svm_pred = svm.predict(scaler.transform(flat_test))
    svm_infer_sec = time.perf_counter() - t0
    svm_acc = float(accuracy_score(y_test, svm_pred))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train[:, None]), torch.from_numpy(y_train).long()),
        batch_size=128,
        shuffle=True,
    )
    cnn = DigitCNN()
    t0 = time.perf_counter()
    history = train_cnn(cnn, train_loader, epochs=3)
    cnn_train_sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    cnn_pred = predict_cnn(cnn, torch.from_numpy(x_test[:, None]))
    cnn_infer_sec = time.perf_counter() - t0
    cnn_acc = float(accuracy_score(y_test, cnn_pred))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=140)
    plot_confusion(axes[0], y_test, svm_pred, f"线性 SVM  {svm_acc:.3f}", 10)
    plot_confusion(axes[1], y_test, cnn_pred, f"CNN  {cnn_acc:.3f}", 10)
    axes[2].plot(np.arange(1, len(history) + 1), history, marker="o")
    axes[2].set_xlabel("轮次")
    axes[2].set_ylabel("训练损失")
    axes[2].set_title("CNN 训练损失")
    axes[2].set_xticks([1, 2, 3])
    fig.suptitle("MNIST 手写数字分类", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "01_mnist_compare.png", bbox_inches="tight")
    plt.close(fig)

    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(y_test), 16, replace=False)
    save_digit_samples(x_test[pick, None], y_test[pick], svm_pred[pick], cnn_pred[pick])

    return {
        "train_images": int(len(y_train)),
        "test_images": int(len(y_test)),
        "image_size": "28×28 灰度",
        "svm_test_accuracy": svm_acc,
        "svm_train_sec": svm_train_sec,
        "svm_infer_sec": svm_infer_sec,
        "svm_parameters": int(svm.coef_.size + svm.intercept_.size),
        "cnn_test_accuracy": cnn_acc,
        "cnn_train_sec": cnn_train_sec,
        "cnn_infer_sec": cnn_infer_sec,
        "cnn_parameters": count_params(cnn),
        "cnn_train_loss": history,
        "cnn_epochs": 3,
    }


def run_faces() -> dict:
    faces = fetch_olivetti_faces(shuffle=True, random_state=SEED)
    images = faces.images.astype(np.float32)
    labels = faces.target
    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.3, random_state=SEED, stratify=labels
    )

    pca = PCA(n_components=40, random_state=SEED)
    t0 = time.perf_counter()
    z_train = pca.fit_transform(x_train.reshape(len(x_train), -1))
    z_test = pca.transform(x_test.reshape(len(x_test), -1))
    svm = SGDClassifier(loss="hinge", alpha=1e-4, max_iter=80, tol=1e-4, random_state=SEED)
    svm.fit(z_train, y_train)
    svm_train_sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    svm_pred = svm.predict(z_test)
    svm_infer_sec = time.perf_counter() - t0
    svm_acc = float(accuracy_score(y_test, svm_pred))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train[:, None]), torch.from_numpy(y_train).long()),
        batch_size=16,
        shuffle=True,
    )
    cnn = FaceCNN()
    t0 = time.perf_counter()
    history = train_cnn(cnn, train_loader, epochs=25, lr=1e-3)
    cnn_train_sec = time.perf_counter() - t0
    train_pred = predict_cnn(cnn, torch.from_numpy(x_train[:, None]))
    t0 = time.perf_counter()
    cnn_pred = predict_cnn(cnn, torch.from_numpy(x_test[:, None]))
    cnn_infer_sec = time.perf_counter() - t0
    cnn_acc = float(accuracy_score(y_test, cnn_pred))
    cnn_train_acc = float(accuracy_score(y_train, train_pred))

    fig, axes = plt.subplots(2, 8, figsize=(12, 3.8), dpi=140)
    for i, ax in enumerate(axes[0]):
        component = pca.components_[i].reshape(64, 64)
        ax.imshow(component, cmap="gray")
        ax.set_title(f"PC{i + 1}", fontsize=8)
        ax.axis("off")
    for i, ax in enumerate(axes[1]):
        ax.imshow(x_test[i], cmap="gray")
        ok = "对" if svm_pred[i] == y_test[i] else "错"
        ok2 = "对" if cnn_pred[i] == y_test[i] else "错"
        ax.set_title(f"ID{y_test[i]} SVM{ok} CNN{ok2}", fontsize=8)
        ax.axis("off")
    fig.suptitle("上：前 8 个特征脸；下：测试人脸及两种方法对错", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "03_faces.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=140)
    ax.plot(np.arange(1, len(history) + 1), history)
    ax.set_xlabel("轮次")
    ax.set_ylabel("训练损失")
    ax.set_title(f"人脸 CNN 训练损失（测试准确率 {cnn_acc:.3f}，训练准确率 {cnn_train_acc:.3f}）")
    fig.tight_layout()
    fig.savefig(OUT / "04_face_loss.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "dataset": "Olivetti Faces，40 人 × 10 张，64×64 灰度",
        "train_images": int(len(y_train)),
        "test_images": int(len(y_test)),
        "pca_components": 40,
        "pca_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        "svm_test_accuracy": svm_acc,
        "svm_train_sec": svm_train_sec,
        "svm_infer_sec": svm_infer_sec,
        "cnn_test_accuracy": cnn_acc,
        "cnn_train_accuracy": cnn_train_acc,
        "cnn_train_sec": cnn_train_sec,
        "cnn_infer_sec": cnn_infer_sec,
        "cnn_parameters": count_params(cnn),
        "cnn_epochs": 25,
    }


def save_summary(mnist: dict, faces: dict) -> None:
    labels = ["MNIST\n线性SVM", "MNIST\nCNN", "人脸\nPCA+SVM", "人脸\nCNN"]
    acc = [
        mnist["svm_test_accuracy"],
        mnist["cnn_test_accuracy"],
        faces["svm_test_accuracy"],
        faces["cnn_test_accuracy"],
    ]
    times = [
        mnist["svm_train_sec"],
        mnist["cnn_train_sec"],
        faces["svm_train_sec"],
        faces["cnn_train_sec"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=140)
    axes[0].bar(labels, acc, color=["#4c78a8", "#f58518", "#4c78a8", "#f58518"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("测试准确率")
    axes[0].set_title("准确率对比")
    for i, value in enumerate(acc):
        axes[0].text(i, value - 0.07, f"{value:.3f}", ha="center", va="top", color="white", fontsize=9)
    axes[1].bar(labels, times, color=["#4c78a8", "#f58518", "#4c78a8", "#f58518"])
    axes[1].set_ylabel("训练时间（秒）")
    axes[1].set_title("训练时间对比")
    fig.suptitle("传统分类器与神经网络", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "05_summary.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    mnist = run_mnist()
    faces = run_faces()
    save_summary(mnist, faces)
    payload = {"mnist": mnist, "faces": faces}
    (OUT / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

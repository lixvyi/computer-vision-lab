"""实验5《图像分类》（课外选做，只做手写数字）

1. 在 MNIST 上训练线性 SVM 和小型卷积神经网络
2. 把用户手写的两页数字切成单字，缩放到 28×28 后分类
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data"
USER = ROOT.parent / "data" / "user"
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 2026
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cpu")
SHEET_LABELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]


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


def plot_confusion(ax, y_true: np.ndarray, y_pred: np.ndarray, title: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(10))
    ax.imshow(matrix, cmap="Blues")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")


def to_mnist_canvas(crop: np.ndarray) -> np.ndarray:
    """把白底黑字的裁剪块变成 MNIST 风格：黑底白字，最长边 20，居中放进 28×28。"""
    ink = 255 - crop
    ys, xs = np.where(ink > 30)
    if len(xs) == 0:
        return np.zeros((28, 28), dtype=np.float32)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ink.shape
    scale = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(ink, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    y0 = (28 - nh) // 2
    x0 = (28 - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas.astype(np.float32) / 255.0


def extract_sheet(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _t, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 120 or h < 25 or w < 8:
            continue
        boxes.append((x, y, w, h, centroids[i][1]))
    if len(boxes) != 10:
        raise RuntimeError(f"{path.name} 检出 {len(boxes)} 个数字，期望 10 个")
    boxes.sort(key=lambda b: b[4])
    top = sorted(boxes[:5], key=lambda b: b[0])
    bottom = sorted(boxes[5:], key=lambda b: b[0])
    ordered = top + bottom
    crops = []
    canvases = []
    for x, y, w, h, _cy in ordered:
        pad = 6
        y0, y1 = max(0, y - pad), min(gray.shape[0], y + h + pad)
        x0, x1 = max(0, x - pad), min(gray.shape[1], x + w + pad)
        crop = gray[y0:y1, x0:x1]
        crops.append(crop)
        canvases.append(to_mnist_canvas(crop))
    return gray, canvases


def main() -> None:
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
    svm_pred = svm.predict(scaler.transform(flat_test))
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
    cnn_pred = predict_cnn(cnn, torch.from_numpy(x_test[:, None]))
    cnn_acc = float(accuracy_score(y_test, cnn_pred))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=140)
    plot_confusion(axes[0], y_test, svm_pred, f"线性 SVM  {svm_acc:.3f}")
    plot_confusion(axes[1], y_test, cnn_pred, f"CNN  {cnn_acc:.3f}")
    axes[2].plot(np.arange(1, len(history) + 1), history, marker="o")
    axes[2].set_xlabel("轮次")
    axes[2].set_ylabel("训练损失")
    axes[2].set_title("CNN 训练损失")
    axes[2].set_xticks([1, 2, 3])
    fig.suptitle("MNIST 手写数字分类", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "01_mnist_compare.png", bbox_inches="tight")
    plt.close(fig)

    user_images = []
    user_labels = []
    sheet_previews = []
    for name in ("exp5_digits_a.jpg", "exp5_digits_b.jpg"):
        preview, canvases = extract_sheet(USER / name)
        sheet_previews.append(preview)
        user_images.extend(canvases)
        user_labels.extend(SHEET_LABELS)
    user_x = np.stack(user_images).astype(np.float32)
    user_y = np.array(user_labels)
    user_svm = svm.predict(scaler.transform(user_x.reshape(len(user_x), -1)))
    user_cnn = predict_cnn(cnn, torch.from_numpy(user_x[:, None]))
    user_svm_acc = float(accuracy_score(user_y, user_svm))
    user_cnn_acc = float(accuracy_score(user_y, user_cnn))

    fig, axes = plt.subplots(2, 10, figsize=(14, 3.8), dpi=140)
    for i in range(20):
        ax = axes[i // 10, i % 10]
        ax.imshow(user_x[i], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"真{user_y[i]}\nS{user_svm[i]} C{user_cnn[i]}", fontsize=8)
        ax.axis("off")
    fig.suptitle(
        f"自写数字：线性 SVM {user_svm_acc:.2f}，CNN {user_cnn_acc:.2f}（S=SVM，C=CNN）",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUT / "02_user_digits.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=140)
    axes[0].imshow(sheet_previews[0], cmap="gray")
    axes[0].set_title("手写数字第 1 页")
    axes[0].axis("off")
    axes[1].imshow(sheet_previews[1], cmap="gray")
    axes[1].set_title("手写数字第 2 页")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "03_digit_sheets.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), dpi=140)
    names = ["MNIST\n线性SVM", "MNIST\nCNN", "自写数字\n线性SVM", "自写数字\nCNN"]
    acc = [svm_acc, cnn_acc, user_svm_acc, user_cnn_acc]
    axes[0].bar(names, acc, color=["#4c78a8", "#f58518", "#4c78a8", "#f58518"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("准确率")
    axes[0].set_title("准确率")
    for i, value in enumerate(acc):
        axes[0].text(i, max(value - 0.08, 0.02), f"{value:.2f}", ha="center", color="white", fontsize=9)
    axes[1].bar(["线性SVM", "CNN"], [svm_train_sec, cnn_train_sec], color=["#4c78a8", "#f58518"])
    axes[1].set_ylabel("训练时间（秒）")
    axes[1].set_title("MNIST 训练时间")
    fig.tight_layout()
    fig.savefig(OUT / "04_summary.png", bbox_inches="tight")
    plt.close(fig)

    payload = {
        "mnist_train": int(len(y_train)),
        "mnist_test": int(len(y_test)),
        "svm_mnist_accuracy": svm_acc,
        "cnn_mnist_accuracy": cnn_acc,
        "svm_train_sec": svm_train_sec,
        "cnn_train_sec": cnn_train_sec,
        "svm_parameters": int(svm.coef_.size + svm.intercept_.size),
        "cnn_parameters": count_params(cnn),
        "cnn_train_loss": history,
        "user_digits": 20,
        "user_labels": user_y.tolist(),
        "user_svm_pred": user_svm.tolist(),
        "user_cnn_pred": user_cnn.tolist(),
        "user_svm_accuracy": user_svm_acc,
        "user_cnn_accuracy": user_cnn_acc,
    }
    (OUT / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

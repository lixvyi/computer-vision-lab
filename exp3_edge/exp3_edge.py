"""实验3《图像的边缘检测》

分别实现 Sobel、Prewitt、Laplace 和 Canny，并显示原图与处理结果。
Canny 按高斯平滑、梯度、非极大值抑制、双阈值滞后连接四步实现。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "user" / "exp3_desk.jpg"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
LAPLACE_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def load_gray(path: Path, max_side: int = 900) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = max_side / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return gray


def convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.filter2D(image.astype(np.float64), ddepth=cv2.CV_64F, kernel=kernel)


def gradient(image: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = convolve(image, kx)
    gy = convolve(image, ky)
    magnitude = np.hypot(gx, gy)
    return gx, gy, magnitude


def to_u8(values: np.ndarray) -> np.ndarray:
    values = np.abs(values)
    peak = values.max()
    if peak == 0:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip(values / peak * 255, 0, 255).astype(np.uint8)


def non_maximum_suppression(magnitude: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """沿梯度方向只保留局部极大值。方向量化到 0°、45°、90°、135°。"""
    quantized = (np.rad2deg(angle) + 180) % 180
    out = np.zeros_like(magnitude)
    padded = np.pad(magnitude, 1, mode="edge")
    h, w = magnitude.shape
    for y in range(h):
        for x in range(w):
            direction = quantized[y, x]
            center = padded[y + 1, x + 1]
            if direction < 22.5 or direction >= 157.5:
                n1, n2 = padded[y + 1, x], padded[y + 1, x + 2]
            elif direction < 67.5:
                n1, n2 = padded[y, x + 2], padded[y + 2, x]
            elif direction < 112.5:
                n1, n2 = padded[y, x + 1], padded[y + 2, x + 1]
            else:
                n1, n2 = padded[y, x], padded[y + 2, x + 2]
            if center >= n1 and center >= n2:
                out[y, x] = center
    return out


def hysteresis(nms: np.ndarray, low_ratio: float = 0.08, high_ratio: float = 0.20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    peak = nms.max()
    low, high = low_ratio * peak, high_ratio * peak
    strong = nms >= high
    weak = (nms >= low) & ~strong
    labels, _count = ndimage.label(strong | weak)
    strong_labels = np.unique(labels[strong])
    strong_labels = strong_labels[strong_labels > 0]
    edges = np.isin(labels, strong_labels)
    return edges, strong, weak


def canny(image: np.ndarray, sigma: float = 1.2) -> dict[str, np.ndarray]:
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    gx, gy, magnitude = gradient(blurred, SOBEL_X, SOBEL_Y)
    angle = np.arctan2(gy, gx)
    nms = non_maximum_suppression(magnitude, angle)
    edges, strong, weak = hysteresis(nms)
    return {
        "blur": blurred,
        "magnitude": magnitude,
        "nms": nms,
        "strong": strong,
        "weak": weak,
        "edges": edges,
    }


def zero_crossings(laplacian: np.ndarray, mag_gate: np.ndarray, gate: float) -> np.ndarray:
    """邻域符号相反且梯度足够大的位置视为 Laplace 过零点。"""
    pos = laplacian > 0
    neg = laplacian < 0
    crossed = np.zeros(laplacian.shape, dtype=bool)
    crossed[:-1, :] |= pos[:-1, :] & neg[1:, :]
    crossed[:-1, :] |= neg[:-1, :] & pos[1:, :]
    crossed[:, :-1] |= pos[:, :-1] & neg[:, 1:]
    crossed[:, :-1] |= neg[:, :-1] & pos[:, 1:]
    return crossed & (mag_gate >= gate)


def main() -> None:
    image = load_gray(DATA)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    _gx, _gy, sobel_mag = gradient(image, SOBEL_X, SOBEL_Y)
    timings["Sobel"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    _gx, _gy, prewitt_mag = gradient(image, PREWITT_X, PREWITT_Y)
    timings["Prewitt"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    lap = convolve(image, LAPLACE_4)
    timings["Laplace"] = time.perf_counter() - t0
    lap_edges = zero_crossings(lap, sobel_mag, gate=float(np.percentile(sobel_mag, 80)))

    t0 = time.perf_counter()
    canny_steps = canny(image, sigma=1.2)
    timings["Canny"] = time.perf_counter() - t0

    panels = [
        ("原图", image, "gray"),
        ("Sobel 梯度幅值", to_u8(sobel_mag), "gray"),
        ("Prewitt 梯度幅值", to_u8(prewitt_mag), "gray"),
        ("Laplace 响应", to_u8(lap), "gray"),
        ("Laplace 过零点", lap_edges, "gray"),
        ("Canny 边缘", canny_steps["edges"], "gray"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=140)
    for ax, (title, pic, cmap) in zip(axes.ravel(), panels):
        ax.imshow(pic, cmap=cmap, vmin=0, vmax=255 if pic.dtype == np.uint8 else 1)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle("Sobel / Prewitt / Laplace / Canny 边缘检测", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "01_edge_operators.png", bbox_inches="tight")
    plt.close(fig)

    step_panels = [
        ("高斯平滑 σ=1.2", canny_steps["blur"]),
        ("梯度幅值", to_u8(canny_steps["magnitude"])),
        ("非极大值抑制", to_u8(canny_steps["nms"])),
        ("滞后连接后的边缘", canny_steps["edges"].astype(np.uint8) * 255),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), dpi=140)
    for ax, (title, pic) in zip(axes, step_panels):
        ax.imshow(pic, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("Canny 的四个关键步骤", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "02_canny_steps.png", bbox_inches="tight")
    plt.close(fig)

    def edge_ratio(mask: np.ndarray) -> float:
        return float(np.mean(mask > 0))

    metrics = {
        "image": f"用户桌面照片 {image.shape[1]}×{image.shape[0]} 灰度",
        "timings_sec": timings,
        "sobel_mean_magnitude": float(sobel_mag.mean()),
        "prewitt_mean_magnitude": float(prewitt_mag.mean()),
        "laplace_zero_crossing_ratio": edge_ratio(lap_edges),
        "canny_edge_ratio": edge_ratio(canny_steps["edges"]),
        "canny_sigma": 1.2,
        "canny_thresholds": "高阈值=0.20×峰值，低阈值=0.08×峰值",
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

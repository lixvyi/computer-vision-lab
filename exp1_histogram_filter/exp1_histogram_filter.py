"""实验1《直方图变换及滤波》

按实验指导书步骤实现：
1. 计算输入图像的灰度直方图
2. 直方图均衡化
3. 叠加高斯噪声与椒盐噪声
4. 均值滤波、中值滤波、高斯滤波
5. 计算滤波后图像的直方图并显示结果
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "user" / "exp1_lab.jpg"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(2026)


def to_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def calc_histogram(image: np.ndarray) -> np.ndarray:
    """灰度直方图：统计 0~255 每个灰度级的像素个数。"""
    return np.bincount(image.ravel(), minlength=256).astype(np.int64)


def equalize_histogram(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """直方图均衡化。

    累计分布函数 CDF 把原灰度 r 映射到
    s = round((cdf(r) - cdf_min) / (N - cdf_min) * 255)，
    使输出直方图尽量均匀，从而拉开低对比度区域。
    """
    hist = calc_histogram(image)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0][0]
    scale = 255.0 / (image.size - cdf_min)
    mapping = np.zeros(256, dtype=np.uint8)
    nonzero = cdf > 0
    mapping[nonzero] = np.clip(np.round((cdf[nonzero] - cdf_min) * scale), 0, 255).astype(np.uint8)
    return mapping[image], mapping


def add_gaussian_noise(image: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(image: np.ndarray, amount: float = 0.05) -> np.ndarray:
    out = image.copy()
    count = int(amount * image.size)
    half = count // 2
    ys = rng.integers(0, image.shape[0], count)
    xs = rng.integers(0, image.shape[1], count)
    out[ys[:half], xs[:half]] = 0
    out[ys[half:], xs[half:]] = 255
    return out


def mean_filter(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """均值滤波：k×k 邻域像素取算术平均，等价于归一化盒式卷积核。"""
    kernel = np.ones((ksize, ksize), dtype=np.float32) / (ksize * ksize)
    return cv2.filter2D(image, ddepth=-1, kernel=kernel)


def gaussian_kernel(ksize: int, sigma: float) -> np.ndarray:
    ax = np.arange(ksize, dtype=np.float64) - (ksize // 2)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def gaussian_filter(image: np.ndarray, ksize: int = 5, sigma: float = 1.2) -> np.ndarray:
    """高斯滤波：用二维高斯核对邻域加权平均，中心权重大、边缘权重小。"""
    kernel = gaussian_kernel(ksize, sigma)
    return cv2.filter2D(image, ddepth=-1, kernel=kernel)


def median_filter(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """中值滤波：用邻域灰度中值代替中心像素，对椒盐脉冲噪声更稳健。"""
    return cv2.medianBlur(image, ksize)


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    mse = np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10((255.0 ** 2) / mse))


def contrast_std(image: np.ndarray) -> float:
    return float(image.astype(np.float64).std())


def show_hist(ax, image: np.ndarray, title: str) -> None:
    hist = calc_histogram(image)
    ax.bar(np.arange(256), hist, width=1.0, color="#3d5a80")
    ax.set_xlim(0, 255)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("灰度级")
    ax.set_ylabel("像素数")


def save_pair(path: Path, images: list[tuple[str, np.ndarray]]) -> None:
    cols = len(images)
    fig, axes = plt.subplots(2, cols, figsize=(3.4 * cols, 6.4), dpi=140)
    if cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for i, (title, image) in enumerate(images):
        axes[0, i].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(title, fontsize=11)
        axes[0, i].axis("off")
        show_hist(axes[1, i], image, title + "直方图")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def load_user_gray(path: Path, max_side: int = 900) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = max_side / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return gray


def main() -> None:
    # 用户拍摄的机房照片，本身对比度偏低，直接做均衡化
    original = load_user_gray(DATA)
    low_contrast = original

    t0 = time.perf_counter()
    equalized, mapping = equalize_histogram(low_contrast)
    t_eq = time.perf_counter() - t0

    gaussian_noisy = add_gaussian_noise(original, sigma=18)
    sp_noisy = add_salt_pepper(original, amount=0.04)

    filters = {
        "均值滤波 5×5": lambda im: mean_filter(im, 5),
        "中值滤波 5×5": lambda im: median_filter(im, 5),
        "高斯滤波 5×5 σ=1.2": lambda im: gaussian_filter(im, 5, 1.2),
    }

    timings: dict[str, float] = {"直方图均衡化": t_eq}
    gauss_filtered: dict[str, np.ndarray] = {}
    sp_filtered: dict[str, np.ndarray] = {}
    for name, fn in filters.items():
        t0 = time.perf_counter()
        gauss_filtered[name] = fn(gaussian_noisy)
        sp_filtered[name] = fn(sp_noisy)
        timings[name] = time.perf_counter() - t0

    save_pair(
        OUT / "01_histogram_equalization.png",
        [("机房原图", low_contrast), ("直方图均衡化", equalized)],
    )
    save_pair(
        OUT / "02_noise.png",
        [("原图", original), ("高斯噪声 σ=18", gaussian_noisy), ("椒盐噪声 4%", sp_noisy)],
    )
    save_pair(
        OUT / "03_filter_gaussian_noise.png",
        [("高斯噪声", gaussian_noisy), *gauss_filtered.items()],
    )
    save_pair(
        OUT / "04_filter_salt_pepper.png",
        [("椒盐噪声", sp_noisy), *sp_filtered.items()],
    )

    metrics = {
        "image": f"用户机房照片 {original.shape[1]}×{original.shape[0]} 灰度",
        "noise": "高斯 σ=18，椒盐 4%",
        "low_contrast_std": contrast_std(low_contrast),
        "equalized_std": contrast_std(equalized),
        "original_std": contrast_std(original),
        "psnr_gaussian_noise": psnr(original, gaussian_noisy),
        "psnr_salt_pepper": psnr(original, sp_noisy),
        "psnr_after_gaussian_noise": {k: psnr(original, v) for k, v in gauss_filtered.items()},
        "psnr_after_salt_pepper": {k: psnr(original, v) for k, v in sp_filtered.items()},
        "timings_sec": timings,
        "equalize_mapping_endpoints": {
            "input_0": int(mapping[0]),
            "input_128": int(mapping[128]),
            "input_255": int(mapping[255]),
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()

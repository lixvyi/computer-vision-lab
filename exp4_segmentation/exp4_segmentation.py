"""实验4《图像分割》

在不同场景上比较三种分割：
1. 阈值分割：手工阈值与 Otsu 自动阈值
2. 区域生长：从种子点按灰度差扩展
3. 分水岭：距离变换上的标记分水岭

并记录分割区域数和计算时间。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage import data
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def to_gray_u8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3:
        image = np.dot(image[..., :3], [0.299, 0.587, 0.114])
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255)
        if image.max() <= 1:
            image = image * 255
        image = image.astype(np.uint8)
    return image


def otsu_threshold(image: np.ndarray) -> int:
    """最大化类间方差，自动选择阈值。"""
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    prob = hist / hist.sum()
    levels = np.arange(256)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * levels)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    sigma_b = np.zeros(256)
    valid = denom > 1e-12
    sigma_b[valid] = (mu_t * omega[valid] - mu[valid]) ** 2 / denom[valid]
    return int(np.argmax(sigma_b))


def threshold_segment(image: np.ndarray, threshold: int) -> np.ndarray:
    return image >= threshold


def region_grow(image: np.ndarray, seeds: list[tuple[int, int]], tolerance: int) -> np.ndarray:
    """多种子区域生长。像素与所属种子灰度差不超过 tolerance 才并入，已被占用的像素不再改派。"""
    h, w = image.shape
    labels = np.zeros((h, w), dtype=np.int32)
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for label, (sy, sx) in enumerate(seeds, start=1):
        if not (0 <= sy < h and 0 <= sx < w) or labels[sy, sx] != 0:
            continue
        seed_value = int(image[sy, sx])
        stack = [(sy, sx)]
        labels[sy, sx] = label
        while stack:
            y, x = stack.pop()
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if ny < 0 or ny >= h or nx < 0 or nx >= w or labels[ny, nx] != 0:
                    continue
                if abs(int(image[ny, nx]) - seed_value) <= tolerance:
                    labels[ny, nx] = label
                    stack.append((ny, nx))
    return labels


def foreground_mask(image: np.ndarray) -> tuple[np.ndarray, int]:
    threshold = otsu_threshold(image)
    # 硬币是亮目标；人物外套是暗目标。取像素更多的那一侧当背景，另一侧当前景。
    bright = image >= threshold
    if bright.mean() > 0.5:
        mask = ~bright
    else:
        mask = bright
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=1)
    return mask, threshold


def watershed_segment(image: np.ndarray, min_distance: int) -> tuple[np.ndarray, np.ndarray, int]:
    mask, threshold = foreground_mask(image)
    distance = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(distance, min_distance=min_distance, labels=mask)
    markers = np.zeros(image.shape, dtype=np.int32)
    for i, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = i
    labels = watershed(-distance, markers, mask=mask)
    return labels, mask, threshold


def colorize(labels: np.ndarray) -> np.ndarray:
    colored = np.zeros((*labels.shape, 3), dtype=np.float32)
    rng = np.random.default_rng(7)
    for label in np.unique(labels):
        if label == 0:
            continue
        colored[labels == label] = rng.random(3)
    return colored


def count_labels(labels: np.ndarray) -> int:
    return int(np.unique(labels[labels > 0]).size)


def run_case(name: str, title: str, image: np.ndarray, seeds: list[tuple[int, int]], tolerance: int, min_distance: int) -> dict:
    record: dict = {"name": name, "shape": list(image.shape)}

    t0 = time.perf_counter()
    manual = threshold_segment(image, 127)
    record["manual_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    otsu_t = otsu_threshold(image)
    otsu_mask = threshold_segment(image, otsu_t)
    record["otsu_sec"] = time.perf_counter() - t0
    record["otsu_threshold"] = otsu_t
    record["otsu_foreground_ratio"] = float(otsu_mask.mean())

    t0 = time.perf_counter()
    grown = region_grow(image, seeds, tolerance)
    record["region_grow_sec"] = time.perf_counter() - t0
    record["region_grow_regions"] = count_labels(grown)
    record["seeds"] = seeds
    record["tolerance"] = tolerance

    t0 = time.perf_counter()
    water, _mask, _t = watershed_segment(image, min_distance)
    record["watershed_sec"] = time.perf_counter() - t0
    record["watershed_regions"] = count_labels(water)
    record["min_distance"] = min_distance

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), dpi=140)
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("原图")
    axes[0, 1].imshow(manual, cmap="gray")
    axes[0, 1].set_title("固定阈值 127")
    axes[0, 2].imshow(otsu_mask, cmap="gray")
    axes[0, 2].set_title(f"Otsu 阈值 {otsu_t}")
    seed_show = np.dstack([image, image, image]).astype(np.uint8)
    for y, x in seeds:
        cv_y = slice(max(0, y - 3), y + 4)
        cv_x = slice(max(0, x - 3), x + 4)
        seed_show[cv_y, cv_x] = (255, 40, 40)
    axes[1, 0].imshow(seed_show)
    axes[1, 0].set_title(f"区域生长种子（容差 {tolerance}）")
    axes[1, 1].imshow(colorize(grown))
    axes[1, 1].set_title(f"区域生长 {count_labels(grown)} 个区域")
    axes[1, 2].imshow(colorize(water))
    axes[1, 2].set_title(f"分水岭 {count_labels(water)} 个区域")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    return record


def coin_seeds(image: np.ndarray) -> list[tuple[int, int]]:
    mask, _t = foreground_mask(image)
    distance = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(distance, min_distance=25, labels=mask)
    return [(int(y), int(x)) for y, x in peaks]


def main() -> None:
    coins = to_gray_u8(data.coins())
    camera = to_gray_u8(data.camera())
    # 显微镜细胞切片，当作医学影像场景
    cells = to_gray_u8(data.cell()[:, :, 0] if data.cell().ndim == 3 else data.cell())
    cell_y, cell_x = np.unravel_index(int(np.argmax(cells)), cells.shape)

    cases = [
        run_case("01_coins", "场景一：硬币（多目标）", coins, coin_seeds(coins), tolerance=28, min_distance=25),
        run_case("02_camera", "场景二：户外人物", camera, [(230, 90), (40, 400)], tolerance=18, min_distance=30),
        run_case(
            "03_cell",
            "场景三：显微细胞",
            cells,
            [(int(cell_y), int(cell_x)), (20, 20)],
            tolerance=75,
            min_distance=20,
        ),
    ]
    (OUT / "metrics.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(cases, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
